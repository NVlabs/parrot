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

#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include "parrot.hpp"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "test_common.hpp"

// Test the stats::norm_cdf function
TEST_CASE("ParrotTest - StatsFunctions") {
    SUBCASE("norm_cdf function") {
        auto arr    = parrot::array<float>({0.0F, 1.0F, -1.0F});
        auto result = parrot::stats::norm_cdf(arr);

        // Expected values from standard normal CDF:
        // norm_cdf(0) = 0.5
        // norm_cdf(1) ≈ 0.8413
        // norm_cdf(-1) ≈ 0.1587
        auto expected = parrot::array<float>({0.5F, 0.8413447F, 0.1586553F});

        CHECK(result.size() == 3);
        auto result_host = result.to_host();

        CHECK(doctest::Approx(result_host[0]) == expected.to_host()[0]);
        CHECK(doctest::Approx(result_host[1]).epsilon(0.0001) ==
              expected.to_host()[1]);
        CHECK(doctest::Approx(result_host[2]).epsilon(0.0001) ==
              expected.to_host()[2]);
    }
}

// Test keep function with a range and stencil as in the example
TEST_CASE("ParrotTest - KeepRangeStencilTest") {
    auto stencil = parrot::array({0, 1, 1, 0, 0, 1, 0, 1});
    // parrot::range(8) -> [1, 2, 3, 4, 5, 6, 7, 8]
    // .minus(1) -> [0, 1, 2, 3, 4, 5, 6, 7]
    // .keep(stencil) -> keep elements where stencil is 1 -> indices [1, 2, 5,
    // 7]
    auto indices  = parrot::range(8).minus(1).keep(stencil);
    auto expected = parrot::array({1, 2, 5, 7});
    CHECK(check_match(indices, expected));
}

// Test the shape functionality
TEST_CASE("ParrotTest - ShapeTest") {
    // Test shape of range
    auto arr1 = parrot::range(10);
    REQUIRE_EQ(arr1.shape().size(), 1);
    CHECK_EQ(arr1.shape()[0], 10);

    // Test shape after operations
    auto arr2 = arr1.times(2);
    REQUIRE_EQ(arr2.shape().size(), 1);
    CHECK_EQ(arr2.shape()[0], 10);

    // Test shape after append
    auto arr3 = arr1.append(11);
    REQUIRE_EQ(arr3.shape().size(), 1);
    CHECK_EQ(arr3.shape()[0], 11);

    // Test shape after prepend
    auto arr4 = arr1.prepend(0);
    REQUIRE_EQ(arr4.shape().size(), 1);
    CHECK_EQ(arr4.shape()[0], 11);

    // Test shape after take
    auto arr5 = arr1.take(5);
    REQUIRE_EQ(arr5.shape().size(), 1);
    CHECK_EQ(arr5.shape()[0], 5);

    // Test shape after filtering
    auto stencil = parrot::array({1, 0, 1, 0, 1, 0, 1, 0, 1, 0});
    auto arr6    = arr1.keep(stencil);
    REQUIRE_EQ(arr6.shape().size(), 1);
    CHECK_EQ(arr6.shape()[0], 5);  // 5 elements kept
}

// Test reshape function (same size)
TEST_CASE("ParrotTest - ReshapeTest") {
    auto arr = parrot::array({1, 2, 3, 4, 5, 6});

    // Reshape to 2x3 (same total size)
    auto reshaped = arr.reshape({2, 3});

    // Check that the shape is correct
    auto shape = reshaped.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(reshaped.nrows(), 2);
    CHECK_EQ(reshaped.ncols(), 3);

    // Verify the total size remains the same
    CHECK_EQ(reshaped.size(), 6);

    // Original array should be unchanged
    REQUIRE_EQ(arr.shape().size(), 1);
    CHECK_EQ(arr.shape()[0], 6);
    CHECK_EQ(arr.size(), 6);

    // Check content
    auto expected = parrot::array({1, 2, 3, 4, 5, 6}).reshape({2, 3});
    CHECK(check_match(reshaped, expected));
}

// Test reshape function with truncation (smaller total size)
TEST_CASE("ParrotTest - ReshapeTruncateTest") {
    auto arr = parrot::array({1, 2, 3, 4, 5, 6});

    // Reshape to 2x2 (smaller total size, truncates to {1, 2, 3, 4})
    auto reshaped = arr.reshape({2, 2});

    // Check that the shape is correct
    auto shape = reshaped.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(reshaped.nrows(), 2);
    CHECK_EQ(reshaped.ncols(), 2);

    // Verify the total size is updated
    CHECK_EQ(reshaped.size(), 4);

    // Original array should be unchanged
    REQUIRE_EQ(arr.shape().size(), 1);
    CHECK_EQ(arr.shape()[0], 6);
    CHECK_EQ(arr.size(), 6);

    // Check content
    auto expected = parrot::array({1, 2, 3, 4});
    CHECK(check_match(reshaped, expected));

    // Check print output
    std::stringstream ss{};
    reshaped.print(ss);
    std::string const expected_print = "1 2\n3 4\n";
    CHECK_EQ(ss.str(), expected_print);
}

// Test reshape function with larger shape (should throw exception)
TEST_CASE("ParrotTest - ReshapeLargerSizeTest") {
    auto arr = parrot::array({1, 2, 3});
    // Reshape to 2x3 (larger total size 6 > 3)
    CHECK_THROWS_AS(static_cast<void>(arr.reshape({2, 3})),
                    std::invalid_argument);
}

// Test cycle function with data cycling (larger total size)
TEST_CASE("ParrotTest - CycleLargerSizeTest") {
    auto arr = parrot::array({1, 2, 3});

    // Cycle to 2x3 (larger total size 6 > 3, cycles data to {1, 2, 3, 1, 2, 3})
    auto cycled = arr.cycle({2, 3});

    // Check that the shape is correct
    auto shape = cycled.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(shape[0], 2);
    CHECK_EQ(shape[1], 3);

    // Verify the total size is updated
    CHECK_EQ(cycled.size(), 6);

    // Original array should be unchanged
    REQUIRE_EQ(arr.shape().size(), 1);
    CHECK_EQ(arr.shape()[0], 3);
    CHECK_EQ(arr.size(), 3);

    // Check content
    auto expected = parrot::array({1, 2, 3, 1, 2, 3});
    CHECK(check_match(cycled, expected));

    // Check print output
    std::stringstream ss{};
    cycled.print(ss);
    std::string const expected_print = "1 2 3\n1 2 3\n";
    CHECK_EQ(ss.str(), expected_print);
}

// Test cycle with equal size (behaves like reshape)
TEST_CASE("ParrotTest - CycleEqualSizeTest") {
    auto arr = parrot::array({1, 2, 3, 4, 5, 6});

    // Cycle to 2x3 (same total size as original)
    auto cycled = arr.cycle({2, 3});

    // Check that the shape is correct
    auto shape = cycled.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(cycled.nrows(), 2);
    CHECK_EQ(cycled.ncols(), 3);

    // Verify the total size remains the same
    CHECK_EQ(cycled.size(), 6);

    // Original array should be unchanged
    REQUIRE_EQ(arr.shape().size(), 1);
    CHECK_EQ(arr.shape()[0], 6);
    CHECK_EQ(arr.size(), 6);

    // Check content
    CHECK(check_match(cycled, arr));  // Should contain the same data

    // Check print output
    std::stringstream ss{};
    cycled.print(ss);
    std::string const expected_print = "1 2 3\n4 5 6\n";
    CHECK_EQ(ss.str(), expected_print);
}

// Test cycle with smaller size (truncates like reshape)
TEST_CASE("ParrotTest - CycleSmallerSizeTest") {
    auto arr = parrot::array({1, 2, 3, 4, 5, 6});

    // Cycle to 2x2 (smaller total size 4 < 6)
    auto cycled = arr.cycle({2, 2});

    // Check that the shape is correct
    auto shape = cycled.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(cycled.nrows(), 2);
    CHECK_EQ(cycled.ncols(), 2);

    // Verify the total size is updated
    CHECK_EQ(cycled.size(), 4);

    // Check content
    auto expected = parrot::array({1, 2, 3, 4});
    CHECK(check_match(cycled, expected));

    // Check print output
    std::stringstream ss{};
    cycled.print(ss);
    std::string const expected_print = "1 2\n3 4\n";
    CHECK_EQ(ss.str(), expected_print);
}

// Test multidimensional printing
TEST_CASE("ParrotTest - MultidimensionalPrintTest") {
    auto arr      = parrot::array({1, 2, 3, 4, 5, 6});
    auto reshaped = arr.reshape({2, 3});

    std::stringstream ss{};
    reshaped.print(ss);
    std::string const expected = "1 2 3\n4 5 6\n";
    CHECK_EQ(ss.str(), expected);

    // Test 3D printing
    auto arr3d_src = parrot::array({1, 2, 3, 4, 5, 6, 7, 8});
    auto arr3d     = arr3d_src.reshape({2, 2, 2});
    std::stringstream ss3d{};
    arr3d.print(ss3d);
    // Expected: Layer 0
    // 1 2 3 4 Layer 1 5 6 7 8(or similar)
    // Just check it doesn't crash and produces output for now
    CHECK(!ss3d.str().empty());
}

// Test rank method
TEST_CASE("ParrotTest - RankTest") {
    // Test rank of a 1D array
    auto arr1 = parrot::array({1, 2, 3, 4});
    CHECK_EQ(arr1.rank(), 1);

    // Test rank of a 2D array
    auto arr2 = arr1.reshape({2, 2});
    CHECK_EQ(arr2.rank(), 2);

    // Test rank of a 3D array
    auto arr3  = parrot::array({1, 2, 3, 4, 5, 6, 7, 8});
    auto arr3d = arr3.reshape({2, 2, 2});
    CHECK_EQ(arr3d.rank(), 3);

    // Test rank of a scalar
    auto scalar = parrot::scalar(42);
    CHECK_EQ(scalar.rank(), 0);
}

// Test scalar constructor
TEST_CASE("ParrotTest - ScalarConstructorTest") {
    // Create a scalar array with value 42
    auto scalar = parrot::scalar(42);
    CHECK_EQ(scalar.rank(), 0);
    CHECK_EQ(scalar.value(), 42);
    CHECK_EQ(scalar.size(), 1);  // Size is 1 for scalar

    // Test the factory function for scalars
    auto scalar2 = parrot::scalar(99);
    CHECK_EQ(scalar2.rank(), 0);
    CHECK_EQ(scalar2.value(), 99);
    CHECK_EQ(scalar2.size(), 1);
}

// Test repeat method
TEST_CASE("ParrotTest - RepeatTest") {
    auto scalar = parrot::scalar(7);

    // Repeat to create a 6-element array
    auto repeated = scalar.repeat(6);
    CHECK_EQ(repeated.size(), 6);

    // Check that the shape is correct (1D)
    auto shape = repeated.shape();
    REQUIRE_EQ(shape.size(), 1);
    CHECK_EQ(shape[0], 6);

    // Check content
    auto expected = parrot::array({7, 7, 7, 7, 7, 7});
    CHECK(check_match(repeated, expected));

    // Check print output
    std::stringstream ss{};
    repeated.print(ss);
    std::string const expected_print = "7 7 7 7 7 7\n";
    CHECK_EQ(ss.str(), expected_print);
}

// Test repeat method with invalid input
TEST_CASE("ParrotTest - RepeatInvalidTest") {
    // Create a non-scalar array
    auto arr = parrot::array({1, 2, 3});
    CHECK_THROWS_AS(static_cast<void>(arr.repeat(5)),
                    std::invalid_argument);  // Should throw exception

    // Create a scalar array
    auto scalar = parrot::scalar(7);
    CHECK_THROWS_AS(static_cast<void>(scalar.repeat(0)),
                    std::invalid_argument);  // Should throw for n=0
    CHECK_THROWS_AS(static_cast<void>(scalar.repeat(-1)),
                    std::invalid_argument);  // Should throw for n<0
}

// Test matrix function
TEST_CASE("ParrotTest - MatrixTest") {
    // Create a matrix with value 7 and shape {3, 4}
    auto mat = parrot::matrix(7, {3, 4});
    CHECK_EQ(mat.size(), 12);

    // Check that the shape is correct (2D)
    auto shape = mat.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(mat.nrows(), 3);
    CHECK_EQ(mat.ncols(), 4);

    // Check content - all elements should be 7
    auto host_vals = mat.to_host();
    REQUIRE_EQ(host_vals.size(), 12);
    for (int const val : host_vals) { CHECK_EQ(val, 7); }

    // Check print output
    std::stringstream ss{};
    mat.print(ss);
    std::string const expected_print = "7 7 7 7\n7 7 7 7\n7 7 7 7\n";
    CHECK_EQ(ss.str(), expected_print);
}

// Test matrix function with invalid inputs
TEST_CASE("ParrotTest - MatrixInvalidTest") {
    CHECK_THROWS_AS(parrot::matrix(5, {10}),
                    std::invalid_argument);  // Shape must have > 1 dimension
    CHECK_THROWS_AS(parrot::matrix(5, {2, 3, 4}),
                    std::invalid_argument);  // Shape must have <= 2 dimensions
    CHECK_THROWS_AS(parrot::matrix(5, {}),
                    std::invalid_argument);  // Shape cannot be empty
}

// Test nested initializer list matrix function
TEST_CASE("ParrotTest - NestedMatrixTest") {
    // Create a 2x3 matrix with integers
    auto mat = parrot::matrix({{1, 2, 3}, {4, 5, 6}});

    // Check size and shape
    CHECK_EQ(mat.size(), 6);
    auto shape = mat.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(mat.nrows(), 2);  // rows
    CHECK_EQ(mat.ncols(), 3);  // cols

    // Check content (row-major order)
    auto expected = parrot::array({1, 2, 3, 4, 5, 6});
    CHECK(check_match(mat, expected));

    // Check print output
    std::stringstream ss{};
    mat.print(ss);
    std::string const expected_print = "1 2 3\n4 5 6\n";
    CHECK_EQ(ss.str(), expected_print);
}

// Test nested initializer list matrix with doubles
TEST_CASE("ParrotTest - NestedMatrixDoubleTest") {
    // Create a 3x2 matrix with doubles
    auto mat = parrot::matrix({{1.5, 2.5}, {3.5, 4.5}, {5.5, 6.5}});

    // Check size and shape
    CHECK_EQ(mat.size(), 6);
    auto shape = mat.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(mat.nrows(), 3);  // rows
    CHECK_EQ(mat.ncols(), 2);  // cols

    // Check content
    auto expected = parrot::array({1.5, 2.5, 3.5, 4.5, 5.5, 6.5});
    CHECK(check_match(mat, expected));
}

// Test nested initializer list matrix with single element
TEST_CASE("ParrotTest - NestedMatrixSingleElementTest") {
    // Create a 1x1 matrix
    auto mat = parrot::matrix({{42}});

    // Check size and shape
    CHECK_EQ(mat.size(), 1);
    auto shape = mat.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(shape[0], 1);  // rows
    CHECK_EQ(shape[1], 1);  // cols

    // Check content
    auto expected = parrot::array({42});
    CHECK(check_match(mat, expected));
}

// Test nested initializer list matrix with invalid inputs
TEST_CASE("ParrotTest - NestedMatrixInvalidTest") {
    // Empty nested list - need explicit type since compiler can't deduce from
    // empty list
    std::initializer_list<std::initializer_list<int>> const empty_nested{};
    CHECK_THROWS_AS(parrot::matrix(empty_nested), std::invalid_argument);

    // Empty inner list - need explicit type since compiler can't deduce from
    // empty inner list
    std::initializer_list<std::initializer_list<int>> const empty_inner{{}};
    CHECK_THROWS_AS(parrot::matrix(empty_inner), std::invalid_argument);

    // Mismatched row lengths
    CHECK_THROWS_AS(parrot::matrix({{1, 2, 3}, {4, 5}}), std::invalid_argument);

    // Another mismatched case
    CHECK_THROWS_AS(parrot::matrix({{1, 2}, {3, 4, 5}, {6, 7}}),
                    std::invalid_argument);
}

// Test transpose function for a 2x3 matrix
TEST_CASE("ParrotTest - Transpose2x3Test") {
    auto arr = parrot::array({1, 2, 3, 4, 5, 6})
                 .reshape({2, 3});  // [[1,2,3],[4,5,6]]
    auto transposed = arr.transpose();
    auto expected   = parrot::array({1, 4, 2, 5, 3, 6})
                      .reshape({3, 2});  // [[1,4],[2,5],[3,6]]

    // Check shape
    auto shape = transposed.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(transposed.nrows(), 3);
    CHECK_EQ(transposed.ncols(), 2);
    CHECK_EQ(transposed.size(), 6);

    // Check content
    CHECK(check_match(transposed, expected));
}

// Test transpose function for a 3x2 matrix (double transpose)
TEST_CASE("ParrotTest - Transpose3x2Test") {
    auto arr = parrot::array({1, 4, 2, 5, 3, 6})
                 .reshape({3, 2});            // [[1,4],[2,5],[3,6]]
    auto transposed_once  = arr.transpose();  // Should be [[1,2,3],[4,5,6]]
    auto transposed_twice = transposed_once
                              .transpose();  // Should be back to original

    // Check shape of single transpose
    auto shape_once = transposed_once.shape();
    REQUIRE_EQ(shape_once.size(), 2);
    CHECK_EQ(shape_once[0], 2);
    CHECK_EQ(shape_once[1], 3);
    CHECK_EQ(transposed_once.size(), 6);

    // Check shape of double transpose
    auto shape_twice = transposed_twice.shape();
    REQUIRE_EQ(shape_twice.size(), 2);
    CHECK_EQ(shape_twice[0], 3);
    CHECK_EQ(shape_twice[1], 2);
    CHECK_EQ(transposed_twice.size(), 6);

    // Check content of double transpose (should match original)
    CHECK(check_match(transposed_twice, arr));
}

// Test transpose function for a single row matrix (1xN)
TEST_CASE("ParrotTest - TransposeSingleRowTest") {
    auto arr = parrot::array({1, 2, 3, 4}).reshape({1, 4});  // [[1,2,3,4]]
    auto transposed = arr.transpose();
    auto expected   = parrot::array({1, 2, 3, 4})
                      .reshape({4, 1});  // [[1],[2],[3],[4]]

    // Check shape
    auto shape = transposed.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(shape[0], 4);
    CHECK_EQ(shape[1], 1);
    CHECK_EQ(transposed.size(), 4);

    // Check content
    CHECK(check_match(transposed, expected));
}

// Test transpose function for a single column matrix (Nx1)
TEST_CASE("ParrotTest - TransposeSingleColumnTest") {
    auto arr = parrot::array({1, 2, 3, 4})
                 .reshape({4, 1});  // [[1],[2],[3],[4]]
    auto transposed = arr.transpose();
    auto expected = parrot::array({1, 2, 3, 4}).reshape({1, 4});  // [[1,2,3,4]]

    // Check shape
    auto shape = transposed.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(transposed.nrows(), 1);
    CHECK_EQ(transposed.ncols(), 4);
    CHECK_EQ(transposed.size(), 4);

    // Check content
    CHECK(check_match(transposed, expected));
}

// Test transpose function for a 1x1 matrix
TEST_CASE("ParrotTest - Transpose1x1Test") {
    auto arr        = parrot::array({42}).reshape({1, 1});  // [[42]]
    auto transposed = arr.transpose();
    auto expected   = parrot::array({42}).reshape({1, 1});  // [[42]]

    // Check shape
    auto shape = transposed.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(shape[0], 1);
    CHECK_EQ(shape[1], 1);
    CHECK_EQ(transposed.size(), 1);

    // Check content
    CHECK(check_match(transposed, expected));
}

// Test transpose function with invalid input (1D array)
TEST_CASE("ParrotTest - TransposeInvalid1DTest") {
    auto arr = parrot::array({1, 2, 3, 4});  // 1D array
    CHECK_THROWS_AS(static_cast<void>(arr.transpose()), std::invalid_argument);
}

// Test transpose function with invalid input (3D array)
TEST_CASE("ParrotTest - TransposeInvalid3DTest") {
    auto arr = parrot::array({1, 2, 3, 4, 5, 6, 7, 8})
                 .reshape({2, 2, 2});  // 3D array
    CHECK_THROWS_AS(static_cast<void>(arr.transpose()), std::invalid_argument);
}

// Test scan with Axis=1 (column-wise)
TEST_CASE("ParrotTest - ScanColTest") {
    auto matrix = parrot::array({1, 2, 3, 4, 5, 6, 7, 8, 9}).reshape({3, 3});

    // Column-wise sums
    auto scan_col_sums     = matrix.scan<1>(parrot::add{});
    auto expected_col_sums = parrot::array({1,
                                            2,
                                            3,
                                            1 + 4,
                                            2 + 5,
                                            3 + 6,
                                            1 + 4 + 7,
                                            2 + 5 + 8,
                                            3 + 6 + 9})
                               .reshape({3, 3});
    CHECK(check_match(scan_col_sums, expected_col_sums));

    // Column-wise prods
    auto scan_col_prods     = matrix.scan<1>(parrot::mul{});
    auto expected_col_prods = parrot::array({1,
                                             2,
                                             3,
                                             1 * 4,
                                             2 * 5,
                                             3 * 6,
                                             1 * 4 * 7,
                                             2 * 5 * 8,
                                             3 * 6 * 9})
                                .reshape({3, 3});
    CHECK(check_match(scan_col_prods, expected_col_prods));

    // Column-wise mins
    auto scan_col_mins     = matrix.scan<1>(parrot::min{});
    auto expected_col_mins = parrot::array({1, 2, 3, 1, 2, 3, 1, 2, 3})
                               .reshape({3, 3});
    CHECK(check_match(scan_col_mins, expected_col_mins));

    // Column-wise maxs
    auto scan_col_maxs     = matrix.scan<1>(parrot::max{});
    auto expected_col_maxs = parrot::array({1, 2, 3, 4, 5, 6, 7, 8, 9})
                               .reshape({3, 3});
    CHECK(check_match(scan_col_maxs, expected_col_maxs));
}

// Test reduce with Axis=1 (column-wise)
TEST_CASE("ParrotTest - ReduceColTest") {
    auto matrix = parrot::array({1, 2, 3, 4, 5, 6, 7, 8, 9}).reshape({3, 3});

    // Column-wise sum: one value per column
    auto col_sums          = matrix.sum<1>();
    auto expected_col_sums = parrot::array({1 + 4 + 7, 2 + 5 + 8, 3 + 6 + 9});
    CHECK(check_match(col_sums, expected_col_sums));

    // Column-wise max
    auto col_maxs          = matrix.maxr<1>();
    auto expected_col_maxs = parrot::array({7, 8, 9});
    CHECK(check_match(col_maxs, expected_col_maxs));

    // Column-wise min
    auto col_mins          = matrix.minr<1>();
    auto expected_col_mins = parrot::array({1, 2, 3});
    CHECK(check_match(col_mins, expected_col_mins));

    // Generic reduce with custom op (product)
    auto col_prods          = matrix.reduce<1>(1, parrot::mul{});
    auto expected_col_prods = parrot::array({1 * 4 * 7, 2 * 5 * 8, 3 * 6 * 9});
    CHECK(check_match(col_prods, expected_col_prods));
}

// Column-wise reduce must reject non-2D arrays
TEST_CASE("ParrotTest - ReduceColInvalidRankTest") {
    auto arr_1d = parrot::array({1, 2, 3, 4});
    CHECK_THROWS_AS(static_cast<void>(arr_1d.sum<1>()), std::runtime_error);

    auto arr_3d = parrot::array({1, 2, 3, 4, 5, 6, 7, 8}).reshape({2, 2, 2});
    CHECK_THROWS_AS(static_cast<void>(arr_3d.sum<1>()), std::runtime_error);
}

// ========================================================================
// Shape Preservation Tests - Binary operations between different dimensions
// ========================================================================
// Leading-axis agreement preserves the shape of the higher-rank operand.

TEST_CASE("ParrotTest - ShapePreservation1D2D") {
    auto arr1d  = parrot::array({1, 2});
    auto arr2d  = parrot::array({10, 20, 30, 40, 50, 60}).reshape({2, 3});
    auto result = arr1d + arr2d;

    // Verify the result has 2D shape
    CHECK_EQ(result.rank(), 2);
    auto shape = result.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(shape[0], 2);
    CHECK_EQ(shape[1], 3);
    CHECK_EQ(result.size(), 6);

    // Verify the computation is correct
    auto expected = parrot::array({11, 21, 31, 42, 52, 62}).reshape({2, 3});
    check_match_eq(result, expected);
}

TEST_CASE("ParrotTest - ShapePreservation2D1D") {
    auto arr2d  = parrot::array({1, 2, 3, 4}).reshape({2, 2});
    auto arr1d  = parrot::array({10, 20});
    auto result = arr2d * arr1d;

    // Verify the result has 2D shape
    CHECK_EQ(result.rank(), 2);
    auto shape = result.shape();
    REQUIRE_EQ(shape.size(), 2);
    CHECK_EQ(shape[0], 2);
    CHECK_EQ(shape[1], 2);
    CHECK_EQ(result.size(), 4);

    // Verify the computation is correct
    auto expected = parrot::array({10, 20, 60, 80}).reshape({2, 2});
    check_match_eq(result, expected);
}

TEST_CASE("ParrotTest - ShapePreservation1D3D") {
    auto arr1d = parrot::array({1, 1});
    auto arr3d = parrot::array({10, 20, 30, 40, 50, 60, 70, 80})
                   .reshape({2, 2, 2});
    auto result = arr1d.add(arr3d);

    // Verify the result has 3D shape
    CHECK_EQ(result.rank(), 3);
    auto shape = result.shape();
    REQUIRE_EQ(shape.size(), 3);
    CHECK_EQ(shape[0], 2);
    CHECK_EQ(shape[1], 2);
    CHECK_EQ(shape[2], 2);
    CHECK_EQ(result.size(), 8);

    // Verify the computation is correct
    auto expected = parrot::array({11, 21, 31, 41, 51, 61, 71, 81})
                      .reshape({2, 2, 2});
    check_match_eq(result, expected);
}

TEST_CASE("ParrotTest - ShapePreservation2D3D") {
    auto arr2d  = parrot::array({1, 2}).reshape({2, 1});
    auto arr3d  = parrot::array({10, 20, 30, 40, 50, 60}).reshape({2, 1, 3});
    auto result = arr2d.minus(arr3d);

    // Verify the result has 3D shape
    CHECK_EQ(result.rank(), 3);
    auto shape = result.shape();
    REQUIRE_EQ(shape.size(), 3);
    CHECK_EQ(shape[0], 2);
    CHECK_EQ(shape[1], 1);
    CHECK_EQ(shape[2], 3);
    CHECK_EQ(result.size(), 6);

    // Verify the computation is correct
    auto expected = parrot::array({-9, -19, -29, -38, -48, -58})
                      .reshape({2, 1, 3});
    check_match_eq(result, expected);
}

TEST_CASE("ParrotTest - ShapePreservationChainedOps") {
    auto arr1d = parrot::array({2, 2});                  // [2]
    auto arr2d = parrot::array({1, 1}).reshape({2, 1});  // [2, 1]
    auto arr3d = parrot::array({3, 3, 3, 3, 3, 3})
                   .reshape({2, 1, 3});  // [2, 1, 3]
    auto result = (arr1d + arr2d) * arr3d;

    CHECK_EQ(result.rank(), 3);
    auto shape = result.shape();
    REQUIRE_EQ(shape.size(), 3);
    CHECK_EQ(shape[0], 2);
    CHECK_EQ(shape[1], 1);
    CHECK_EQ(shape[2], 3);
    CHECK_EQ(result.size(), 6);

    // Verify the computation: (2+1)*3 = 9 for all elements
    auto expected = parrot::array({9, 9, 9, 9, 9, 9}).reshape({2, 1, 3});
    check_match_eq(result, expected);
}

TEST_CASE("ParrotTest - ShapePreservationDifferentOps") {
    auto arr1d = parrot::array({12, 20});
    auto arr2d = parrot::array({2, 3, 4, 5}).reshape({2, 2});

    SUBCASE("Division preserves 2D shape") {
        auto result = arr1d.div(arr2d);
        CHECK_EQ(result.rank(), 2);
        auto shape = result.shape();
        CHECK_EQ(shape[0], 2);
        CHECK_EQ(shape[1], 2);

        auto expected = parrot::array({6, 4, 5, 4}).reshape({2, 2});
        check_match_eq(result, expected);
    }

    SUBCASE("Min/Max operations preserve 2D shape") {
        auto result_min = arr1d.min(arr2d);
        CHECK_EQ(result_min.rank(), 2);
        auto shape_min = result_min.shape();
        CHECK_EQ(shape_min[0], 2);
        CHECK_EQ(shape_min[1], 2);

        auto result_max = arr1d.max(arr2d);
        CHECK_EQ(result_max.rank(), 2);
        auto shape_max = result_max.shape();
        CHECK_EQ(shape_max[0], 2);
        CHECK_EQ(shape_max[1], 2);
    }

    SUBCASE("Comparison operations preserve 2D shape") {
        auto result_lt = arr1d.lt(arr2d);
        CHECK_EQ(result_lt.rank(), 2);
        auto shape_lt = result_lt.shape();
        CHECK_EQ(shape_lt[0], 2);
        CHECK_EQ(shape_lt[1], 2);

        auto result_eq = arr1d.eq(arr2d);
        CHECK_EQ(result_eq.rank(), 2);
        auto shape_eq = result_eq.shape();
        CHECK_EQ(shape_eq[0], 2);
        CHECK_EQ(shape_eq[1], 2);
    }
}

TEST_CASE("ParrotTest - ShapePreservationScalarLike") {
    auto arr1d_single = parrot::array({5});                      // [1]
    auto arr2d_single = parrot::array({10}).reshape({1, 1});     // [1, 1]
    auto arr3d_single = parrot::array({15}).reshape({1, 1, 1});  // [1, 1, 1]

    SUBCASE("1D + 2D single element preserves 2D") {
        auto result = arr1d_single.add(arr2d_single);
        CHECK_EQ(result.rank(), 2);
        auto shape = result.shape();
        CHECK_EQ(shape[0], 1);
        CHECK_EQ(shape[1], 1);
        CHECK_EQ(result.size(), 1);
    }

    SUBCASE("2D + 3D single element preserves 3D") {
        auto result = arr2d_single.times(arr3d_single);
        CHECK_EQ(result.rank(), 3);
        auto shape = result.shape();
        CHECK_EQ(shape[0], 1);
        CHECK_EQ(shape[1], 1);
        CHECK_EQ(shape[2], 1);
        CHECK_EQ(result.size(), 1);
    }
}

TEST_CASE("ParrotTest - LeadingAxisAgreementValidation") {
    auto matrix = parrot::range(6).reshape({2, 3});
    CHECK_THROWS_AS(matrix.add(parrot::range(3)), std::invalid_argument);
    CHECK_THROWS_AS(parrot::array({1}).add(matrix), std::invalid_argument);
    CHECK_THROWS_AS(matrix.add(parrot::range(6)), std::invalid_argument);
    CHECK_THROWS_AS(matrix.add(matrix.reshape({3, 2})), std::invalid_argument);
    CHECK_THROWS_AS(matrix.add(matrix.reshape({2, 1, 3})),
                    std::invalid_argument);
}

TEST_CASE("ParrotTest - LeadingAxisAgreementOrderAndLifetime") {
    auto matrix = parrot::array({1, 2, 3, 4, 5, 6}).reshape({2, 3});
    auto prefix = parrot::array({10, 20});
    check_match_eq(prefix.minus(matrix),
                   parrot::array({9, 8, 7, 16, 15, 14}).reshape({2, 3}));
    check_match_eq(matrix.minus(prefix),
                   parrot::array({-9, -8, -7, -16, -15, -14}).reshape({2, 3}));
    // Both temporary allocations must remain alive in the returned lazy view.
    auto result = parrot::array({10, 20}).add(
      parrot::array({1, 2, 3, 4, 5, 6}).reshape({2, 3}));
    check_match_eq(result,
                   parrot::array({11, 12, 13, 24, 25, 26}).reshape({2, 3}));
    auto custom = prefix.map2(
      matrix, [] __host__ __device__(int a, int b) { return a - 2 * b; });
    check_match_eq(custom, parrot::array({8, 6, 4, 12, 10, 8}).reshape({2, 3}));
    auto scalar = parrot::array({7}).reshape({});
    check_match_eq(scalar.minus(matrix),
                   parrot::array({6, 5, 4, 3, 2, 1}).reshape({2, 3}));
}

TEST_CASE("ParrotTest - LeadingAxisAgreementMasksAndEmptyAxes") {
    auto selected = parrot::array({10, 0, 20})
                      .filter([] __host__ __device__(int x) { return x > 0; });
    auto matrix = parrot::range(6).reshape({2, 3});
    check_match_eq(selected.add(matrix),
                   parrot::array({11, 12, 13, 24, 25, 26}).reshape({2, 3}));
    auto empty  = parrot::array<int>({}).reshape({2, 0, 3});
    auto result = parrot::array({1, 2}).add(empty);
    CHECK_EQ(result.shape(), (std::vector<int>{2, 0, 3}));
    CHECK_EQ(result.size(), 0);
    CHECK(result.to_host().empty());
    CHECK_EQ(empty.minus(parrot::scalar(3)).size(), 0);
    CHECK_THROWS_AS(static_cast<void>(empty.reshape({1})),
                    std::invalid_argument);
    CHECK_THROWS_AS(static_cast<void>(empty.reshape({-1, 0})),
                    std::invalid_argument);
    CHECK_THROWS_AS(static_cast<void>(empty.reshape({2147483647, 2})),
                    std::invalid_argument);
    auto leading_empty = parrot::array<int>({}).reshape({0, 3});
    CHECK_EQ(parrot::array<int>({}).add(leading_empty).shape(),
             (std::vector<int>{0, 3}));
}

TEST_CASE("ParrotTest - LeadingAxisAgreementRowSoftmax") {
    using namespace parrot::literals;
    auto y      = parrot::array({1, 2, 3, 4, 5, 6}).reshape({2, 3});
    auto e      = y.minus(y.maxr(2_ic)).exp();
    auto result = e.div(e.sum(2_ic));
    static_assert(std::is_same_v<typename decltype(result)::value_type, float>);
    CHECK_EQ(result.shape(), (std::vector<int>{2, 3}));
    auto values = result.to_host();
    for (int row = 0; row < 2; ++row) {
        CHECK(values[row * 3] == doctest::Approx(0.09003057));
        CHECK(values[row * 3 + 1] == doctest::Approx(0.24472848));
        CHECK(values[row * 3 + 2] == doctest::Approx(0.66524096));
    }
}
