// SPDX-License-Identifier: MIT
// Independent benchmark driver. The external Volume Cartographer implementation
// linked when building this program is distributed separately under the GPL.
#include "vc/core/util/InpaintSurface.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    static_assert(sizeof(float) == 4);
    if (argc != 3) return 1;
    const int h = std::atoi(argv[1]);
    const int w = std::atoi(argv[2]);
    if (h < 5 || h > 256 || w < 5 || w > 256) return 2;
    cv::Mat_<cv::Vec3f> v(h, w);
    const size_t n = 3 * static_cast<size_t>(h) * w;
    if (!v.isContinuous() || std::fread(v.data, sizeof(float), n, stdin) != n) return 3;
    const int count = vc::core::util::inpaintSurfaceHoles(v);
    std::int32_t filled = count;
    if (std::fwrite(&filled, 4, 1, stdout) != 1) return 4;
    return std::fwrite(v.data, sizeof(float), n, stdout) == n ? 0 : 5;
}
