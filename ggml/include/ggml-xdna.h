#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_XDNA_NAME "XDNA"

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_xdna_init(void);

GGML_BACKEND_API bool ggml_backend_is_xdna(ggml_backend_t backend);

GGML_BACKEND_API int  ggml_backend_xdna_get_device_count(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_xdna_reg(void);

#ifdef  __cplusplus
}
#endif
