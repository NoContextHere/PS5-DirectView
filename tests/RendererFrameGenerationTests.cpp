#include "Renderer.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <string>

unsigned width=256,height=128;

struct D3DRendererTestAccess {
    static ID3D11Device* Device(D3DRenderer& r) { return r.device_.Get(); }
    static ID3D11DeviceContext* Context(D3DRenderer& r) { return r.context_.Get(); }
    static ID3D11Texture2D* Midpoint(D3DRenderer& r) { return r.midpointTexture_.Get(); }
    static bool Generated(D3DRenderer& r) { return r.showMidpoint_; }
};
void check(bool value,const char* text) { if (!value) throw std::runtime_error(text); }
unsigned char pattern(int x,int y,int channel) {
    const float v=0.5f+0.22f*std::sin(x*0.19f+channel)+0.18f*std::cos(y*0.27f+x*0.07f+channel);
    return static_cast<unsigned char>(v*255);
}
VideoFrame frame(unsigned sequence,int shift) {
    VideoFrame f;
    f.format.width=width; f.format.height=height; f.format.stride=width*4;
    f.format.fps=60; f.format.pixel=PixelFormat::BGRA; f.sequence=sequence;
    check(SUCCEEDED(MFCreateMemoryBuffer(width*height*4,&f.buffer)),"buffer");
    BYTE* bytes=nullptr; DWORD max=0,len=0;
    check(SUCCEEDED(f.buffer->Lock(&bytes,&max,&len)),"lock");
    for(unsigned y=0;y<height;++y) for(unsigned x=0;x<width;++x) {
        for(int c=0;c<3;++c) bytes[(y*width+x)*4+c]=pattern(int(x)-shift,int(y),c);
        bytes[(y*width+x)*4+3]=255;
    }
    f.buffer->Unlock(); f.buffer->SetCurrentLength(width*height*4);
    return f;
}
int main(int argc,char**) {
    if (argc>1) { width=1920; height=1080; }
    CoInitializeEx(nullptr,COINIT_MULTITHREADED); MFStartup(MF_VERSION);
    HWND window=CreateWindowExW(0,L"STATIC",L"DirectView render test",WS_OVERLAPPEDWINDOW,
        0,0,512,256,nullptr,nullptr,GetModuleHandle(nullptr),nullptr);
    HWND window60=nullptr;
    int result=0;
    try {
        // 30 fps game in a 60 Hz capture: odd capture frames bring a new game
        // frame (moved 8 px), even ones repeat it. The detector needs a few
        // frames (plus GPU readback) to lock before midpoints appear.
        auto shiftOf=[](unsigned s){ return 8*int((s+1)/2); };
        D3DRenderer r; r.Initialize(window); r.SetVSync(false); r.SetFrameGeneration(true);
        bool early=false;
        for(unsigned s=1;s<=6;++s) { r.Render(frame(s,shiftOf(s))); early|=D3DRendererTestAccess::Generated(r); }
        check(!early,"generated before the 30-in-60 detector locked");
        bool wrongParity=false;
        for(unsigned s=7;s<=20;++s) {
            r.Render(frame(s,shiftOf(s)));
            if(D3DRendererTestAccess::Generated(r) && s%2==0) wrongParity=true;
        }
        check(!wrongParity,"midpoint generated on a repeated capture frame");
        const unsigned last=21; const int shift=shiftOf(last), prior=shiftOf(last-1);
        auto sample=frame(last,shift);
        const auto started=std::chrono::steady_clock::now();
        r.Render(sample);
        check(D3DRendererTestAccess::Generated(r),"midpoint was not generated");
        auto* image=D3DRendererTestAccess::Midpoint(r);
        D3D11_TEXTURE2D_DESC d{}; image->GetDesc(&d);
        d.Usage=D3D11_USAGE_STAGING; d.BindFlags=0; d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> read;
        check(SUCCEEDED(D3DRendererTestAccess::Device(r)->CreateTexture2D(&d,nullptr,&read)),"readback texture");
        auto* ctx=D3DRendererTestAccess::Context(r);
        ctx->ClearState(); ctx->CopyResource(read.Get(),image);
        D3D11_MAPPED_SUBRESOURCE m{};
        check(SUCCEEDED(ctx->Map(read.Get(),0,D3D11_MAP_READ,0,&m)),"readback map");
        double generatedError=0,endpointError=0; int count=0;
        for(int y=24;y<104;++y) for(int x=40;x<216;++x) for(int c=0;c<3;++c) {
            const int expected=pattern(x-(shift+prior)/2,y,c);
            const auto* row=static_cast<const BYTE*>(m.pData)+y*m.RowPitch;
            generatedError+=std::abs(int(row[x*4+c])-expected);
            endpointError+=std::abs(int(pattern(x-shift,y,c))-expected); ++count;
        }
        ctx->Unmap(read.Get(),0);
        printf("%ux%u midpoint render + synchronous readback: %.2f ms\n",
            width,height,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count());
        printf("Generated midpoint MAE %.3f vs endpoint MAE %.3f (8-bit levels)\n",generatedError/count,endpointError/count);
        check(generatedError<endpointError*0.65,"motion midpoint does not improve position accuracy");
        check(r.BuiltinInterpolationStatus()==std::wstring(L"30 fps game found: generating 60 fps."),"status line");
        r.Render(frame(last+1,shift)); check(!D3DRendererTestAccess::Generated(r),"repeat must present the real frame");
        r.Render(frame(last+4,shift+16)); check(!D3DRendererTestAccess::Generated(r),"gap must not interpolate across it");

        // A 60 fps game: every capture frame is new, so nothing is generated.
        // A window holds one flip-model swap chain, so this renderer gets its own.
        window60=CreateWindowExW(0,L"STATIC",L"DirectView render test 60",WS_OVERLAPPEDWINDOW,
            0,0,512,256,nullptr,nullptr,GetModuleHandle(nullptr),nullptr);
        check(window60!=nullptr,"second test window");
        D3DRenderer sixty; sixty.Initialize(window60); sixty.SetVSync(false); sixty.SetFrameGeneration(true);
        bool generated60=false;
        for(unsigned s=1;s<=40;++s) { sixty.Render(frame(s,4*int(s))); generated60|=D3DRendererTestAccess::Generated(sixty); }
        check(!generated60,"a 60 fps game was interpolated");
        check(sixty.BuiltinInterpolationStatus()==std::wstring(L"The game runs at 60 fps: passing frames through."),
              "60 fps status line");

        // A frame generation stage (RIFE) that asks for 30-in-60 measurements
        // gets them from the renderer: new game frames (odd) change, repeats
        // (even) don't, and nothing is measured across a capture gap.
        struct PhaseStage : IFrameGenStage {
            std::vector<std::pair<std::uint64_t,double>> got;
            bool OnFrame(ID3D11DeviceContext*,const StageFrame&,const StagePresentFn&) override { return false; }
            bool WantsPhaseMeasurements() const override { return true; }
            void OnPhaseMeasurement(std::uint64_t s,double d) override { got.emplace_back(s,d); }
            StageStatus Status() const override { return {}; }
        };
        auto stageOwned=std::make_unique<PhaseStage>(); PhaseStage* stage=stageOwned.get();
        r.SetFrameGeneration(false); r.SetFrameGenStage(std::move(stageOwned));
        for(unsigned s=101;s<=112;++s) r.Render(frame(s,shiftOf(s)));
        r.Render(frame(115,shiftOf(115))); // gap: 113 and 114 never arrive
        for(unsigned s=116;s<=124;++s) r.Render(frame(s,shiftOf(s)));
        check(stage->got.size()>=12,"stage got too few phase measurements");
        std::uint64_t lastSeq=0;
        for(const auto& [s,d]:stage->got) {
            check(s>lastSeq,"phase measurements out of order");
            check(s!=101 && s!=115,"measured across a capture gap");
            check(s%2 ? d>1.0 : d<0.05,"phase measurement does not match the content");
            lastSeq=s;
        }
        printf("Stage phase measurements: %zu, last sequence %llu\n",stage->got.size(),
               static_cast<unsigned long long>(lastSeq));
        check(!D3DRendererTestAccess::Generated(r),"built-in interpolator ran next to a stage");
        r.SetFrameGenStage(nullptr);
        r.SetFrameGeneration(true);

        r.SetFsrUpscaling(true); r.Resize(512,256); r.Redraw();
        r.SetFrameGeneration(false); r.Render(frame(last+5,shift+16));
        check(!D3DRendererTestAccess::Generated(r),"disabled mode generated a frame");
        puts("D3D11 motion interpolation and FSR presentation smoke tests passed");
    } catch(const std::exception& e) { fprintf(stderr,"FAIL: %s\n",e.what()); result=1; }
    if (window60) DestroyWindow(window60);
    DestroyWindow(window); MFShutdown(); CoUninitialize(); return result;
}
