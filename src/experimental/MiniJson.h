#pragma once
// Small JSON reader for every JSON file DirectView reads: the model sidecars
// (*.nire.json, *.onnx.json), the engine sidecars (<engine>.json) and
// models/manifest.json. It parses the whole JSON grammar into a tree, so
// nested objects, escapes and key order can't confuse it the way a
// find-the-key scraper can. No allocations beyond the tree, and
// platform-neutral so it is unit-tested everywhere (tests/NireTests.cpp).
// Quote() is the matching writer for the one file DirectView writes itself.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace minijson {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object; // file order; the last duplicate key wins

    bool IsNull() const { return type == Type::Null; }
    bool IsBool() const { return type == Type::Bool; }
    bool IsNumber() const { return type == Type::Number; }
    bool IsString() const { return type == Type::String; }
    bool IsArray() const { return type == Type::Array; }
    bool IsObject() const { return type == Type::Object; }

    // Member of an object, or nullptr (also when this is not an object).
    const Value* Get(std::string_view key) const {
        if (type != Type::Object) return nullptr;
        for (auto it = object.rbegin(); it != object.rend(); ++it)
            if (it->first == key) return &it->second;
        return nullptr;
    }

    // Typed member lookups. A missing key, a null, or a value of another type
    // gives the fallback, so each reader decides what "absent" means.
    std::string StringOr(std::string_view key, std::string fallback = {}) const {
        const Value* v = Get(key);
        return v && v->IsString() ? v->string : std::move(fallback);
    }
    double NumberOr(std::string_view key, double fallback) const {
        const Value* v = Get(key);
        return v && v->IsNumber() ? v->number : fallback;
    }
};

// A whole number within +-1e9 (versions, sizes, counts). Returns false and
// leaves `out` unchanged for anything else: missing, null, a string, 1.5, 1e300.
inline bool ToInt(const Value* v, int& out) {
    if (!v || !v->IsNumber() || !std::isfinite(v->number) || v->number != std::floor(v->number)) return false;
    if (v->number < -1e9 || v->number > 1e9) return false;
    out = static_cast<int>(v->number);
    return true;
}

namespace detail {

class Parser {
public:
    explicit Parser(std::string_view text) : s_(text) {}

    bool Run(Value& out, std::string& error) {
        SkipBom();
        if (!ParseValue(out, 0)) { error = error_ + " (at byte " + std::to_string(pos_) + ")"; return false; }
        SkipSpace();
        if (pos_ != s_.size()) { error = "unexpected text after the JSON value (at byte " + std::to_string(pos_) + ")"; return false; }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;

    bool Fail(const char* why) { if (error_.empty()) error_ = why; return false; }
    void SkipBom() { if (s_.substr(0, 3) == "\xEF\xBB\xBF") pos_ = 3; }
    void SkipSpace() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) ++pos_;
    }
    bool Literal(std::string_view word) {
        if (s_.substr(pos_, word.size()) != word) return false;
        pos_ += word.size();
        return true;
    }

    bool ParseValue(Value& v, int depth) {
        if (depth > kMaxDepth) return Fail("nesting is too deep");
        SkipSpace();
        if (pos_ >= s_.size()) return Fail("unexpected end of text");
        const char c = s_[pos_];
        if (c == '{') return ParseObject(v, depth);
        if (c == '[') return ParseArray(v, depth);
        if (c == '"') { v.type = Value::Type::String; return ParseString(v.string); }
        if (Literal("true")) { v.type = Value::Type::Bool; v.boolean = true; return true; }
        if (Literal("false")) { v.type = Value::Type::Bool; v.boolean = false; return true; }
        if (Literal("null")) { v.type = Value::Type::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return ParseNumber(v);
        // Python's json module writes these for non-finite floats; accept them as null.
        if (Literal("NaN") || Literal("Infinity") || Literal("-Infinity")) { v.type = Value::Type::Null; return true; }
        return Fail("expected a value");
    }

    bool ParseObject(Value& v, int depth) {
        v.type = Value::Type::Object;
        ++pos_; // {
        SkipSpace();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        for (;;) {
            SkipSpace();
            if (pos_ >= s_.size() || s_[pos_] != '"') return Fail("expected a quoted key");
            std::string key;
            if (!ParseString(key)) return false;
            SkipSpace();
            if (pos_ >= s_.size() || s_[pos_] != ':') return Fail("expected ':' after a key");
            ++pos_;
            Value member;
            if (!ParseValue(member, depth + 1)) return false;
            v.object.emplace_back(std::move(key), std::move(member));
            SkipSpace();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            return Fail("expected ',' or '}' in an object");
        }
    }

    bool ParseArray(Value& v, int depth) {
        v.type = Value::Type::Array;
        ++pos_; // [
        SkipSpace();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        for (;;) {
            Value item;
            if (!ParseValue(item, depth + 1)) return false;
            v.array.push_back(std::move(item));
            SkipSpace();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            return Fail("expected ',' or ']' in an array");
        }
    }

    static void AppendUtf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    bool Hex4(std::uint32_t& out) {
        if (pos_ + 4 > s_.size()) return Fail("truncated \\u escape");
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<std::uint32_t>(c - 'A' + 10);
            else return Fail("bad hex digit in a \\u escape");
        }
        return true;
    }

    bool ParseString(std::string& out) {
        ++pos_; // opening quote
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return Fail("control character inside a string");
            if (c != '\\') { out += c; continue; }
            if (pos_ >= s_.size()) break;
            const char e = s_[pos_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    std::uint32_t cp = 0;
                    if (!Hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) { // surrogate pair
                        std::uint32_t lo = 0;
                        if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') return Fail("unpaired surrogate");
                        pos_ += 2;
                        if (!Hex4(lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return Fail("unpaired surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return Fail("unpaired surrogate");
                    }
                    AppendUtf8(out, cp);
                    break;
                }
                default: return Fail("unknown escape in a string");
            }
        }
        return Fail("unterminated string");
    }

    bool ParseNumber(Value& v) {
        const std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        auto digits = [&] { const std::size_t b = pos_; while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_; return pos_ > b; };
        if (!digits()) return Fail("bad number");
        if (pos_ < s_.size() && s_[pos_] == '.') { ++pos_; if (!digits()) return Fail("bad number"); }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (!digits()) return Fail("bad number");
        }
        // Classic-locale stream: strtod would misread "1.5" under a comma-decimal
        // locale, and floating-point from_chars is missing from older libc++.
        std::istringstream in(std::string(s_.substr(start, pos_ - start)));
        in.imbue(std::locale::classic());
        double d = 0.0;
        in >> d;
        if (in.fail()) return Fail("bad number");
        v.type = Value::Type::Number;
        v.number = d;
        return true;
    }

    std::string_view s_;
    std::size_t pos_ = 0;
    std::string error_;
};

} // namespace detail

// Parses `text`. On failure returns false and sets `error` to a short reason
// with the byte offset.
inline bool Parse(std::string_view text, Value& out, std::string& error) {
    out = Value{};
    return detail::Parser(text).Run(out, error);
}

// `text` as a quoted JSON string. Bytes >= 0x80 pass through unchanged (the
// text is UTF-8), so Parse(Quote(x)) gives back x for any input.
inline std::string Quote(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += esc;
                } else {
                    out += c;
                }
        }
    }
    out += '"';
    return out;
}

} // namespace minijson
