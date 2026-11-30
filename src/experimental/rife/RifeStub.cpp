// Placeholder used when DirectView is built without RIFE.
#include "RifeStage.h"

bool RifeBackendAvailable() { return false; }
bool RifeOrtBackendAvailable() { return false; }

std::unique_ptr<IRifeStage> CreateRifeStage(ID3D11Device*, const RifeSettings&,
                                            std::wstring& error) {
    error = L"This build has no RIFE backend (configure with -DDIRECTVIEW_ENABLE_RIFE=ON).";
    return nullptr;
}
