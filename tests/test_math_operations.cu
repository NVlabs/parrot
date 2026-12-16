/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include "parrot.hpp"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "test_common.hpp"

TEST_CASE("Floating math promotes integers and retains explicit precision") {
    auto input       = parrot::array({1, 2, 3});
    auto exponential = input.exp();
    auto logarithm   = input.log();
    auto root        = input.sqrt();
    static_assert(
      std::is_same_v<typename decltype(exponential)::value_type, float>);
    static_assert(
      std::is_same_v<typename decltype(logarithm)::value_type, float>);
    static_assert(std::is_same_v<typename decltype(root)::value_type, float>);
    CHECK(exponential.to_host()[1] == doctest::Approx(std::exp(2.0F)));
    CHECK(logarithm.to_host()[1] == doctest::Approx(std::log(2.0F)));
    CHECK(root.to_host()[1] == doctest::Approx(std::sqrt(2.0F)));
    auto single = input.as<float>().exp();
    auto wide   = input.as<double>().exp().log().sqrt();
    static_assert(std::is_same_v<typename decltype(single)::value_type, float>);
    static_assert(std::is_same_v<typename decltype(wide)::value_type, double>);
    CHECK(wide.to_host()[1] == doctest::Approx(std::sqrt(2.0)));
    auto lazy = parrot::range(3).add(1).exp();
    CHECK(lazy.to_host()[1] == doctest::Approx(std::exp(3.0F)));
}

TEST_CASE(
  "True division promotes scalar and array operands without truncation") {
    auto input  = parrot::array({1, 2, 3});
    auto scalar = input.div(2);
    auto zipped = input.div(parrot::array({2, 2, 2}));
    auto wide   = input.div(0.5);
    static_assert(std::is_same_v<typename decltype(scalar)::value_type, float>);
    static_assert(std::is_same_v<typename decltype(zipped)::value_type, float>);
    static_assert(std::is_same_v<typename decltype(wide)::value_type, double>);
    CHECK(scalar.to_host() == std::vector<float>{0.5F, 1.0F, 1.5F});
    CHECK(zipped.to_host() == scalar.to_host());
    CHECK(wide.to_host() == std::vector<double>{2.0, 4.0, 6.0});
    CHECK((input / 2).to_host() == scalar.to_host());
    CHECK(input.idiv(2).to_host() == std::vector<int>{0, 1, 1});
}

TEST_CASE(
  "Floating promotion keeps masked maps lazy and supports stable softmax") {
    auto input    = parrot::array({99, 1, 2, 3});
    auto selected = input.keep(parrot::array({0, 1, 1, 1})).exp().div(2);
    static_assert(
      std::is_same_v<typename decltype(selected)::value_type, float>);
    CHECK(selected.storage() == input.storage());
    CHECK(selected.apply().to_host() == selected.to_host());
    CHECK(selected.to_host()[1] == doctest::Approx(std::exp(2.0F) / 2.0F));
    auto values    = parrot::array({1, 2, 3});
    auto exponents = values.minus(values.maxr()).exp();
    auto softmax   = exponents.div(exponents.sum());
    static_assert(
      std::is_same_v<typename decltype(softmax)::value_type, float>);
    CHECK(softmax.sum().value() == doctest::Approx(1.0F));
    CHECK(softmax.to_host()[2] == doctest::Approx(0.66524096F));
}

TEST_CASE("Scalar maps retain pending selections without eager work") {
    test_detail::evaluation_counters counters;
    auto values = parrot::array({0, 2, 0, 4});
    auto mask   = parrot::array({0, 2, 0, -1})
                  .map(test_detail::observed_mask{counters.data()});
    auto observe = test_detail::observed_value{counters.data()};
    auto op      = [observe] __host__ __device__(int value, int scalar) {
        return observe(value) + scalar;
    };
    auto result = values.keep(mask).map2(3, op).times(2);

    CHECK_EQ(counters.get(0), 0);
    CHECK_EQ(counters.get(2), 0);
    CHECK(result.storage() == values.storage());
    CHECK(result.to_host() == std::vector<int>{106, 56});
    CHECK_EQ(counters.get(0), 2);
    CHECK_EQ(counters.get(1), 0);
    counters.reset();
    CHECK_EQ(result.sum().value(), 162);
    CHECK_EQ(counters.get(0), 2);
    CHECK_EQ(counters.get(1), 0);
}

TEST_CASE("Masked scalar maps retain conversion and accumulator types") {
    auto values = parrot::array({1, 2, 3}).keep(parrot::array({0, 2, -1}));
    CHECK(values.add(0.5).to_host() == std::vector<int>{2, 3});
    auto array_scalar = values.map2(
      parrot::scalar(0.5), [] __host__ __device__(int value, double scalar) {
          return value + scalar;
      });
    CHECK(array_scalar.to_host() == std::vector<double>{2.5, 3.5});

    auto bytes = parrot::array(std::vector<std::uint8_t>{200, 100, 7})
                   .keep(parrot::array({1, -1, 0}));
    auto byte_op = [] __host__ __device__(std::uint8_t value,
                                          std::uint8_t scalar)
      -> std::uint8_t { return value + scalar; };
    auto result = bytes.map2(0, byte_op);
    static_assert(std::is_same_v<typename decltype(result.sum())::value_type,
                                 std::uint8_t>);
    CHECK_EQ(result.sum().value(), 44);
    auto predicate = bytes.gt(150);
    static_assert(
      parrot::is_boolean_v<typename decltype(predicate)::properties_type>);
    CHECK_EQ(predicate.sum().value(), 1);
}

TEST_CASE("Masked scalar maps handle empty selections and temporary sources") {
    test_detail::evaluation_counters counters;
    auto observe = test_detail::observed_value{counters.data()};
    auto op      = [observe] __host__ __device__(int value, int scalar) {
        return observe(value) + scalar;
    };
    auto none = parrot::array({0, 0}).keep(parrot::array({0, 0})).map2(7, op);
    CHECK_EQ(counters.get(0), 0);
    CHECK(none.to_host().empty());
    CHECK_EQ(none.sum().value(), 0);
    CHECK_EQ(counters.get(0), 0);

    auto empty = parrot::array(std::vector<int>{})
                   .keep(parrot::array(std::vector<int>{}))
                   .add(5);
    CHECK(empty.to_host().empty());
    CHECK_EQ(empty.sum().value(), 0);
    auto temporary = parrot::array({1, 2, 3})
                       .keep(parrot::array({0, 1, 1}))
                       .add(5)
                       .times(2);
    CHECK(temporary.to_host() == std::vector<int>{14, 16});
}

// Test double function
TEST_CASE("ParrotTest - DoubleTest") {
    auto arr    = parrot::array({1, 2, 3, 4});
    auto result = arr.dble().sum();
    CHECK_EQ(result.value(), 20);  // sum of [2,4,6,8] = 20
}

// Test half function
TEST_CASE("ParrotTest - HalfTest") {
    auto arr    = parrot::array({2, 4, 6, 8});
    auto result = arr.half().sum();
    CHECK_EQ(result.value(), 10);  // sum of [1,2,3,4] = 10
}

// Test half with odd numbers
TEST_CASE("ParrotTest - HalfOddTest") {
    auto arr    = parrot::array({1, 3, 5, 7});
    auto result = arr.half().sum();
    CHECK_EQ(result.value(),
             6);  // sum of [0,1,2,3] = 6 (integer division truncates)
}

// Test half with floating point values
TEST_CASE("ParrotTest - HalfFloatTest") {
    auto arr    = parrot::array<float>({1.0F, 3.0F, 5.0F, 7.0F});
    auto result = arr.half().sum();
    CHECK(result.value() ==
          doctest::Approx(8.0F));  // sum of [0.5,1.5,2.5,3.5] = 8.0
}

// Test abs function with mixed sign values
TEST_CASE("ParrotTest - AbsTest") {
    auto arr    = parrot::array({-2, 3, -5, 7});
    auto result = arr.abs().sum();
    CHECK_EQ(result.value(), 17);  // sum of [2,3,5,7] = 17
}

// Test abs function with all negative values
TEST_CASE("ParrotTest - AbsNegativeTest") {
    auto arr    = parrot::array({-10, -20, -30});
    auto result = arr.abs().sum();
    CHECK_EQ(result.value(), 60);  // sum of [10,20,30] = 60
}

// Test abs function with floating point values
TEST_CASE("ParrotTest - AbsFloatTest") {
    auto arr    = parrot::array<float>({-1.5F, 2.5F, -3.5F});
    auto result = arr.abs().sum();
    CHECK(result.value() ==
          doctest::Approx(7.5F));  // sum of [1.5,2.5,3.5] = 7.5
}

// Test log function with positive values
TEST_CASE("ParrotTest - LogTest") {
    auto arr             = parrot::array<float>({1.0F, 2.0F, 3.0F});
    auto result          = arr.log().sum();
    float const expected = std::log(1.0F) + std::numbers::ln2_v<float> +
                           std::log(3.0F);
    CHECK(result.value() == doctest::Approx(expected));
}

// Test log function with e values
TEST_CASE("ParrotTest - LogETest") {
    auto arr = parrot::array<float>(
      {1.0F, std::numbers::e_v<float>, std::exp(2.0F)});
    auto result = arr.log().sum();
    CHECK(result.value() ==
          doctest::Approx(3.0F));  // sum of log(1)=0, log(e)=1, log(e²)=2 = 3
}

// Test exp function with values
TEST_CASE("ParrotTest - ExpTest") {
    auto arr             = parrot::array<float>({0.0F, 1.0F, 2.0F});
    auto result          = arr.exp().sum();
    float const expected = 1.0F + std::numbers::e_v<float> + std::exp(2.0F);
    CHECK(result.value() == doctest::Approx(expected));
}

// Test exp function with log values (they should cancel out)
TEST_CASE("ParrotTest - ExpLogTest") {
    auto arr    = parrot::array<float>({1.0F, 2.0F, 3.0F});
    auto result = arr.log().exp();
    CHECK(result.to_host()[0] == doctest::Approx(1.0F));
    CHECK(result.to_host()[1] == doctest::Approx(2.0F));
    CHECK(result.to_host()[2] == doctest::Approx(3.0F));
}

// Test sqrt function with perfect squares
TEST_CASE("ParrotTest - SqrtPerfectSquaresTest") {
    auto arr    = parrot::array<float>({4.0F, 9.0F, 16.0F, 25.0F});
    auto result = arr.sqrt().sum();
    CHECK(result.value() == doctest::Approx(14.0F));  // sum of [2,3,4,5] = 14
}

// Test sqrt function with non-perfect squares
TEST_CASE("ParrotTest - SqrtTest") {
    auto arr             = parrot::array<float>({2.0F, 3.0F, 5.0F});
    auto result          = arr.sqrt().sum();
    float const expected = std::numbers::sqrt2_v<float> +
                           std::numbers::sqrt3_v<float> + std::sqrt(5.0F);
    CHECK(result.value() == doctest::Approx(expected));
}

// Test sq function (square)
TEST_CASE("ParrotTest - SqTest") {
    auto arr    = parrot::array({1, 2, 3, 4});
    auto result = arr.sq().sum();
    CHECK_EQ(result.value(), 30);  // sum of [1,4,9,16] = 30
}

// Test sq function with negative values
TEST_CASE("ParrotTest - SqNegativeTest") {
    auto arr    = parrot::array({-1, -2, 3});
    auto result = arr.sq().sum();
    CHECK_EQ(result.value(), 14);  // sum of [1,4,9] = 14
}

// Test odd function with mixed values
TEST_CASE("ParrotTest - OddTest") {
    auto arr    = parrot::array({1, 2, 3, 4, 5});
    auto result = arr.odd().sum();
    CHECK_EQ(result.value(), 3);  // 1,3,5 are odd, so sum of [1,0,1,0,1] = 3
}

// Test odd function with all even values
TEST_CASE("ParrotTest - OddAllEvenTest") {
    auto arr    = parrot::array({2, 4, 6, 8});
    auto result = arr.odd().sum();
    CHECK_EQ(result.value(), 0);  // all even, so sum of [0,0,0,0] = 0
}

// Test even function with mixed values
TEST_CASE("ParrotTest - EvenTest") {
    auto arr    = parrot::array({1, 2, 3, 4, 5});
    auto result = arr.even().sum();
    CHECK_EQ(result.value(), 2);  // 2,4 are even, so sum of [0,1,0,1,0] = 2
}

// Test even function with all odd values
TEST_CASE("ParrotTest - EvenAllOddTest") {
    auto arr    = parrot::array({1, 3, 5, 7});
    auto result = arr.even().sum();
    CHECK_EQ(result.value(), 0);  // all odd, so sum of [0,0,0,0] = 0
}

namespace {
template <typename Array>
auto materialize_on_gpu(const Array& input) {
    using T = typename Array::value_type;
    thrust::device_vector<T> device(input.size());
    thrust::copy(thrust::device, input.begin(), input.end(), device.begin());
    thrust::host_vector<T> host = device;
    return std::vector<T>(host.begin(), host.end());
}
}  // namespace

TEST_CASE("ParrotTest - DrandKnownSequence") {
    auto bounds = parrot::range(8).as<double>().times(0).add(4294967296.0);
    auto draws  = bounds.drand();
    std::vector<double> expected{1083814273.0,
                                 378494188.0,
                                 2479403867.0,
                                 955863294.0,
                                 1613448261.0,
                                 110225632.0,
                                 1921058495.0,
                                 508781842.0};
    CHECK(materialize_on_gpu(draws) == expected);
    CHECK(draws.to_host() == expected);
    CHECK(materialize_on_gpu(bounds.drand(42U)) == expected);
    CHECK(materialize_on_gpu(draws) == expected);
    CHECK(materialize_on_gpu(bounds.drand(1234U)) != expected);
    CHECK(draws.storage() == nullptr);
}

TEST_CASE("ParrotTest - DrandSkipAheadAndComposition") {
    auto bounds         = parrot::range(4097).times(0).add(100);
    auto draws          = bounds.drand(1234U);
    auto actual         = materialize_on_gpu(draws);
    std::uint32_t state = 1234U;
    for (auto value : actual) {
        state = 1664525U * state + 1013904223U;
        CHECK_EQ(
          value,
          static_cast<int>(static_cast<std::uint64_t>(state) * 100U >> 32U));
    }
    CHECK(materialize_on_gpu(draws.rev().take(3)) ==
          std::vector<int>{actual[4096], actual[4095], actual[4094]});
    CHECK(materialize_on_gpu(draws.add(1).take(3)) ==
          std::vector<int>{actual[0] + 1, actual[1] + 1, actual[2] + 1});
    // A high random-access index must not require a linear number of draws.
    auto huge = parrot::range(1000000000).times(0).add(100).drand(1234U);
    auto tail = materialize_on_gpu(huge.rev().take(1));
    REQUIRE_EQ(tail.size(), 1);
    CHECK_EQ(tail[0], 75);  // State at index 999999999 is 3235251922.
}

TEST_CASE("ParrotTest - DrandShapeMaskAndEmpty") {
    auto bounds = parrot::array({100, 100, 100, 100});
    auto matrix = bounds.reshape({2, 2}).drand();
    CHECK(matrix.shape() == std::vector<int>{2, 2});
    CHECK(materialize_on_gpu(matrix) == std::vector<int>{25, 8, 57, 22});
    auto mask = parrot::array({1, 0, 1, 0});
    CHECK(materialize_on_gpu(bounds.keep(mask).drand()) ==
          std::vector<int>{25, 8});
    CHECK(materialize_on_gpu(parrot::array<int>({}).drand()).empty());
    CHECK(materialize_on_gpu(parrot::array({0, 1, 0, 1}).drand()) ==
          std::vector<int>{0, 0, 0, 0});
    CHECK(materialize_on_gpu(parrot::array({100, 100, 100, 100}).drand(0U)) ==
          std::vector<int>{23, 27, 81, 66});
}

TEST_CASE("ParrotTest - DrandFullWidthIntegerBounds") {
    auto u64   = std::numeric_limits<std::uint64_t>::max();
    auto draws = parrot::array<std::uint64_t>({u64, u64, u64, u64}).drand();
    CHECK(materialize_on_gpu(draws) ==
          std::vector<std::uint64_t>{4654946857473015807ULL,
                                     1625620159186075647ULL,
                                     10648958522340933631ULL,
                                     4105401587176833023ULL});
    auto i64 = std::numeric_limits<std::int64_t>::min();
    CHECK(
      materialize_on_gpu(parrot::array<std::int64_t>({i64, i64}).drand()) ==
      std::vector<std::int64_t>{-2327473428736507904LL, -812810079593037824LL});
}

TEST_CASE("ParrotTest - DrandFloatBounds") {
    // This seed's first state is UINT32_MAX, which rounds to 1 in float32.
    constexpr auto seed = 653637408U;
    for (auto value : {1.0F,
                       std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::min(),
                       std::numeric_limits<float>::denorm_min()}) {
        auto actual = materialize_on_gpu(
          parrot::array<float>({value}).drand(seed));
        REQUIRE_EQ(actual.size(), 1);
        CHECK_EQ(actual[0], std::nextafter(value, 0.0F));
    }
    auto bounds   = parrot::array<float>({10.0F, 0.0F, 30.0F, 40.0F});
    auto actual   = materialize_on_gpu(bounds.drand());
    auto original = bounds.to_host();
    for (std::size_t i = 0; i < actual.size(); ++i) {
        CHECK_GE(actual[i], 0.0F);
        if (original[i] == 0.0F) {
            CHECK_EQ(actual[i], 0.0F);
        } else {
            CHECK_LT(actual[i], original[i]);
        }
    }
}

// Test rand with integer array
TEST_CASE("ParrotTest - RandIntTest") {
    auto arr         = parrot::array({10, 20, 30, 40});
    auto result      = arr.rand();
    auto result_host = result.to_host();
    auto arr_host    = arr.to_host();

    REQUIRE_EQ(result_host.size(), arr_host.size());
    for (size_t i = 0; i < result_host.size(); i++) {
        CHECK_GE(result_host[i], 0);
        // rand() generates in [0, N), so should be strictly less than N if N >
        // 0
        if (arr_host[i] > 0) {
            CHECK_LT(result_host[i], arr_host[i]);
        } else {
            CHECK_EQ(result_host[i], 0);  // rand(0) should be 0
        }
    }
}

// Test rand with floating point array
TEST_CASE("ParrotTest - RandFloatTest") {
    auto arr         = parrot::array<float>({10.0F, 20.0F, 0.0F, 40.0F});
    auto result      = arr.rand();
    auto result_host = result.to_host();
    auto arr_host    = arr.to_host();

    REQUIRE_EQ(result_host.size(), arr_host.size());
    for (size_t i = 0; i < result_host.size(); i++) {
        CHECK_GE(result_host[i], 0.0F);
        // randf() generates in [0, N), should be strictly less than N if N > 0
        if (arr_host[i] > 0.0F) {
            CHECK_LT(result_host[i], arr_host[i]);
        } else {
            CHECK_EQ(result_host[i], 0.0F);  // randf(0.0) should be 0.0
        }
    }
}
