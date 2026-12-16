#include "parrot.hpp"

using namespace parrot::literals;

auto softmax(auto matrix) {
    auto z    = matrix - matrix.maxr(2_ic);
    auto num  = z.exp();
    auto den  = num.sum(2_ic);
    return num / den;
}

int main() {
    auto matrix = parrot::range(6).as<float>().reshape({2, 3});
    softmax(matrix).print();
}
