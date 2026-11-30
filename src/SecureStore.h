#pragma once

#include <cstdint>
#include <optional>
#include <vector>

// Small secrets (Remote Play pairing keys) encrypted per-user with DPAPI and
// stored under HKCU\Software\PS5DirectView.
namespace secure_store {
bool Save(const wchar_t* name, const std::vector<std::uint8_t>& plain);
std::optional<std::vector<std::uint8_t>> Load(const wchar_t* name);
void Erase(const wchar_t* name);
}
