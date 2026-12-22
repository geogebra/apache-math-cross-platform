/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.commons.math3.util;

import org.junit.Assert;
import org.junit.Test;

/**
 * Tests for the methods the GWT fork kept in its trimmed-down {@link FastMath}
 * (asinh, acosh, atanh, nextAfter), taken from the 3.6.1 FastMathTest.
 * The other 3.6.1 FastMath tests were dropped together with the methods they test
 * (the fork delegates to java.lang.Math instead), as were the Dfp-based accuracy tests.
 */
public class FastMathTest {

    @Test
    public void testHyperbolicInverses() {
        double maxErr = 0;
        for (double x = -30; x < 30; x += 0.01) {
            maxErr = Math.max(maxErr, Math.abs(x - Math.sinh(FastMath.asinh(x))) / (2 * Math.ulp(x)));
        }
        Assert.assertEquals(0, maxErr, 3);

        maxErr = 0;
        for (double x = 1; x < 30; x += 0.01) {
            maxErr = Math.max(maxErr, Math.abs(x - Math.cosh(FastMath.acosh(x))) / (2 * Math.ulp(x)));
        }
        Assert.assertEquals(0, maxErr, 2);

        maxErr = 0;
        for (double x = -1 + Precision.EPSILON; x < 1 - Precision.EPSILON; x += 0.0001) {
            maxErr = Math.max(maxErr, Math.abs(x - Math.tanh(FastMath.atanh(x))) / (2 * Math.ulp(x)));
        }
        // GWT fork: tolerance relaxed (orig: 2, measured 2.5); same algorithm as 3.6.1 but
        // atanh uses Math.log and the check uses Math.tanh instead of FastMath.log/tanh
        Assert.assertEquals(0, maxErr, 3);

    }

    @Test
    public void testHyperbolicInversesSpecial() {
        // asinh: signed zeros, infinities and NaN
        Assert.assertEquals(Double.doubleToLongBits(-0.0), Double.doubleToLongBits(FastMath.asinh(-0.0)));
        Assert.assertEquals(Double.doubleToLongBits(0.0), Double.doubleToLongBits(FastMath.asinh(0.0)));
        Assert.assertEquals(Double.POSITIVE_INFINITY, FastMath.asinh(Double.POSITIVE_INFINITY), 0);
        Assert.assertEquals(Double.NEGATIVE_INFINITY, FastMath.asinh(Double.NEGATIVE_INFINITY), 0);
        Assert.assertTrue(Double.isNaN(FastMath.asinh(Double.NaN)));

        // acosh: infinity, arguments below 1 and NaN
        Assert.assertEquals(Double.POSITIVE_INFINITY, FastMath.acosh(Double.POSITIVE_INFINITY), 0);
        Assert.assertTrue(Double.isNaN(FastMath.acosh(Math.nextDown(1.0))));
        Assert.assertTrue(Double.isNaN(FastMath.acosh(0.0)));
        Assert.assertTrue(Double.isNaN(FastMath.acosh(Double.NEGATIVE_INFINITY)));
        Assert.assertTrue(Double.isNaN(FastMath.acosh(Double.NaN)));
        Assert.assertEquals(Double.doubleToLongBits(0.0), Double.doubleToLongBits(FastMath.acosh(1.0)));

        // MATH-1692: Detect overflow in sqrt(a * a +/- 1) and (2 * a)
        // (expected values were computed upstream with AccurateMath.log, the fork uses Math.log)
        Assert.assertTrue(Double.isNaN(FastMath.acosh(-Double.MAX_VALUE)));
        Assert.assertEquals(-710.4758600739439, FastMath.asinh(-Double.MAX_VALUE), Math.ulp(710.4758600739439));
        Assert.assertEquals(710.4758600739439, FastMath.asinh(Double.MAX_VALUE), Math.ulp(710.4758600739439));
        Assert.assertEquals(710.4758600739439, FastMath.acosh(Double.MAX_VALUE), Math.ulp(710.4758600739439));
        // Value from mpmath.asinh version 1.4.1
        Assert.assertEquals(-461.210165779369082082748645271, FastMath.asinh(-1e200), Math.ulp(461.2101657793691));
        Assert.assertEquals(461.210165779369082082748645271, FastMath.asinh(1e200), Math.ulp(461.2101657793691));
        Assert.assertEquals(461.210165779369082082748645271, FastMath.acosh(1e200), Math.ulp(461.2101657793691));

        // around the thresholds 2^27 and 2^1023 the result stays monotonic and accurate
        for (double a : new double[] { 0x1p27, 0x1p1023 }) {
            final double below = Math.nextDown(a);
            Assert.assertTrue(FastMath.asinh(below) <= FastMath.asinh(a));
            Assert.assertTrue(FastMath.acosh(below) <= FastMath.acosh(a));
            Assert.assertEquals(Math.log(a) + Math.log(2), FastMath.asinh(a), 2 * Math.ulp(FastMath.asinh(a)));
            Assert.assertEquals(Math.log(a) + Math.log(2), FastMath.acosh(a), 2 * Math.ulp(FastMath.acosh(a)));
        }
    }

    @Test
    public void testNextAfter() {
        // 0x402fffffffffffff 0x404123456789abcd -> 4030000000000000
        Assert.assertEquals(16.0, FastMath.nextAfter(15.999999999999998, 34.27555555555555), 0.0);

        // 0xc02fffffffffffff 0x404123456789abcd -> c02ffffffffffffe
        Assert.assertEquals(-15.999999999999996, FastMath.nextAfter(-15.999999999999998, 34.27555555555555), 0.0);

        // 0x402fffffffffffff 0x400123456789abcd -> 402ffffffffffffe
        Assert.assertEquals(15.999999999999996, FastMath.nextAfter(15.999999999999998, 2.142222222222222), 0.0);

        // 0xc02fffffffffffff 0x400123456789abcd -> c02ffffffffffffe
        Assert.assertEquals(-15.999999999999996, FastMath.nextAfter(-15.999999999999998, 2.142222222222222), 0.0);

        // 0x4020000000000000 0x404123456789abcd -> 4020000000000001
        Assert.assertEquals(8.000000000000002, FastMath.nextAfter(8.0, 34.27555555555555), 0.0);

        // 0xc020000000000000 0x404123456789abcd -> c01fffffffffffff
        Assert.assertEquals(-7.999999999999999, FastMath.nextAfter(-8.0, 34.27555555555555), 0.0);

        // 0x4020000000000000 0x400123456789abcd -> 401fffffffffffff
        Assert.assertEquals(7.999999999999999, FastMath.nextAfter(8.0, 2.142222222222222), 0.0);

        // 0xc020000000000000 0x400123456789abcd -> c01fffffffffffff
        Assert.assertEquals(-7.999999999999999, FastMath.nextAfter(-8.0, 2.142222222222222), 0.0);

        // 0x3f2e43753d36a223 0x3f2e43753d36a224 -> 3f2e43753d36a224
        Assert.assertEquals(2.308922399667661E-4, FastMath.nextAfter(2.3089223996676606E-4, 2.308922399667661E-4), 0.0);

        // 0x3f2e43753d36a223 0x3f2e43753d36a223 -> 3f2e43753d36a223
        Assert.assertEquals(2.3089223996676606E-4, FastMath.nextAfter(2.3089223996676606E-4, 2.3089223996676606E-4), 0.0);

        // 0x3f2e43753d36a223 0x3f2e43753d36a222 -> 3f2e43753d36a222
        Assert.assertEquals(2.3089223996676603E-4, FastMath.nextAfter(2.3089223996676606E-4, 2.3089223996676603E-4), 0.0);

        // 0x3f2e43753d36a223 0xbf2e43753d36a224 -> 3f2e43753d36a222
        Assert.assertEquals(2.3089223996676603E-4, FastMath.nextAfter(2.3089223996676606E-4, -2.308922399667661E-4), 0.0);

        // 0x3f2e43753d36a223 0xbf2e43753d36a223 -> 3f2e43753d36a222
        Assert.assertEquals(2.3089223996676603E-4, FastMath.nextAfter(2.3089223996676606E-4, -2.3089223996676606E-4), 0.0);

        // 0x3f2e43753d36a223 0xbf2e43753d36a222 -> 3f2e43753d36a222
        Assert.assertEquals(2.3089223996676603E-4, FastMath.nextAfter(2.3089223996676606E-4, -2.3089223996676603E-4), 0.0);

        // 0xbf2e43753d36a223 0x3f2e43753d36a224 -> bf2e43753d36a222
        Assert.assertEquals(-2.3089223996676603E-4, FastMath.nextAfter(-2.3089223996676606E-4, 2.308922399667661E-4), 0.0);

        // 0xbf2e43753d36a223 0x3f2e43753d36a223 -> bf2e43753d36a222
        Assert.assertEquals(-2.3089223996676603E-4, FastMath.nextAfter(-2.3089223996676606E-4, 2.3089223996676606E-4), 0.0);

        // 0xbf2e43753d36a223 0x3f2e43753d36a222 -> bf2e43753d36a222
        Assert.assertEquals(-2.3089223996676603E-4, FastMath.nextAfter(-2.3089223996676606E-4, 2.3089223996676603E-4), 0.0);

        // 0xbf2e43753d36a223 0xbf2e43753d36a224 -> bf2e43753d36a224
        Assert.assertEquals(-2.308922399667661E-4, FastMath.nextAfter(-2.3089223996676606E-4, -2.308922399667661E-4), 0.0);

        // 0xbf2e43753d36a223 0xbf2e43753d36a223 -> bf2e43753d36a223
        Assert.assertEquals(-2.3089223996676606E-4, FastMath.nextAfter(-2.3089223996676606E-4, -2.3089223996676606E-4), 0.0);

        // 0xbf2e43753d36a223 0xbf2e43753d36a222 -> bf2e43753d36a222
        Assert.assertEquals(-2.3089223996676603E-4, FastMath.nextAfter(-2.3089223996676606E-4, -2.3089223996676603E-4), 0.0);

    }

    @Test
    public void testDoubleNextAfterSpecialCases() {
        Assert.assertEquals(-Double.MAX_VALUE,FastMath.nextAfter(Double.NEGATIVE_INFINITY, 0D), 0D);
        Assert.assertEquals(Double.MAX_VALUE,FastMath.nextAfter(Double.POSITIVE_INFINITY, 0D), 0D);
        Assert.assertEquals(Double.NaN,FastMath.nextAfter(Double.NaN, 0D), 0D);
        Assert.assertEquals(Double.POSITIVE_INFINITY,FastMath.nextAfter(Double.MAX_VALUE, Double.POSITIVE_INFINITY), 0D);
        Assert.assertEquals(Double.NEGATIVE_INFINITY,FastMath.nextAfter(-Double.MAX_VALUE, Double.NEGATIVE_INFINITY), 0D);
        Assert.assertEquals(Double.MIN_VALUE, FastMath.nextAfter(0D, 1D), 0D);
        Assert.assertEquals(-Double.MIN_VALUE, FastMath.nextAfter(0D, -1D), 0D);
        Assert.assertEquals(0D, FastMath.nextAfter(Double.MIN_VALUE, -1), 0D);
        Assert.assertEquals(0D, FastMath.nextAfter(-Double.MIN_VALUE, 1), 0D);
    }
}
