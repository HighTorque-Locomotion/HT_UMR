#pragma once
#include <ATen/ATen.h>
namespace umr {
at::Tensor soma_rodrigues(at::Tensor vectors);
at::Tensor soma_quaternion_normalize(at::Tensor q);
at::Tensor soma_quaternion_conjugate(at::Tensor q);
at::Tensor soma_quaternion_multiply(at::Tensor a, at::Tensor b);
at::Tensor soma_matrix_quaternion(at::Tensor r);
at::Tensor soma_quaternion_twist(at::Tensor q, at::Tensor axis);
at::Tensor soma_axis_rotation(at::Tensor angles, int axis, at::Tensor signs);
at::Tensor soma_matrix_euler(at::Tensor r);
at::Tensor soma_bind_alignment(at::Tensor bind, at::Tensor starts,
                               at::Tensor ends);
} // namespace umr
