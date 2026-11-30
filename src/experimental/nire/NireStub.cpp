// Placeholder used when DirectView is built without NIRE.
#include "NireStage.h"

bool NireBackendAvailable() { return false; }

std::unique_ptr<INireStage> CreateNireStage(ID3D11Device*, const NireSettings&,
                                            std::wstring& error) {
    error = L"This build has no NIRE backend (configure with -DDIRECTVIEW_ENABLE_NIRE=ON).";
    return nullptr;
}
