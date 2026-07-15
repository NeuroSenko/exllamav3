#pragma once

#include <ATen/Tensor.h>

void dsv4_hc_pre
(
    const at::Tensor& x,
    const at::Tensor& mixes,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_w,
    at::Tensor& h,
    at::Tensor& post,
    at::Tensor& comb,
    int iters,
    double eps,
    double hc_eps
);

void dsv4_hc_post
(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post,
    const at::Tensor& comb,
    at::Tensor& out
);
