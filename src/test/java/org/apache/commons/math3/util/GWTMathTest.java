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

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.Random;

import org.junit.Assert;
import org.junit.Test;

public class GWTMathTest {

    private static final double[] SPECIAL_VALUES = {
        0.0, -0.0, Double.MIN_VALUE, -Double.MIN_VALUE, Double.MIN_NORMAL, -Double.MIN_NORMAL,
        Double.MIN_NORMAL - Double.MIN_VALUE, Double.MAX_VALUE, -Double.MAX_VALUE,
        Double.MAX_VALUE / 2, Double.MAX_VALUE / 3, 0x1p52, 0x1p53, 0x1p54, 0x1p1023, -0x1p1023,
        0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0,
        0.1, -0.1, 0.49999999999999994, Math.PI, -Math.PI, 1e300, -1e300, 1e-300, -1e-300,
        Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY
    };

    private static void assertSameAsJdk(double x, double y) {
        assertBitEquals("IEEEremainder(" + x + ", " + y + ")",
                        Math.IEEEremainder(x, y), GWTMath.IEEEremainder(x, y));
    }

    private static void assertBitEquals(String msg, double expected, double actual) {
        Assert.assertEquals(msg + ": expected " + expected + " but was " + actual,
                            Double.doubleToLongBits(expected), Double.doubleToLongBits(actual));
    }

    @Test
    public void testIEEEremainderSpecialCases() {
        assertBitEquals("NaN dividend", Double.NaN, GWTMath.IEEEremainder(Double.NaN, 1.0));
        assertBitEquals("NaN divisor", Double.NaN, GWTMath.IEEEremainder(1.0, Double.NaN));
        assertBitEquals("infinite dividend", Double.NaN, GWTMath.IEEEremainder(Double.POSITIVE_INFINITY, 1.0));
        assertBitEquals("zero divisor", Double.NaN, GWTMath.IEEEremainder(1.0, -0.0));
        assertBitEquals("infinite divisor", -1.0, GWTMath.IEEEremainder(-1.0, Double.POSITIVE_INFINITY));
        assertBitEquals("zero dividend", -0.0, GWTMath.IEEEremainder(-0.0, 1.0));
        assertBitEquals("zero result keeps dividend sign", -0.0, GWTMath.IEEEremainder(-4.0, 2.0));
        assertBitEquals("negative dividend", -1.0, GWTMath.IEEEremainder(-1.0, 3.0));
        assertBitEquals("negative divisor", -1.0, GWTMath.IEEEremainder(5.0, -3.0));
        // quotient rounded to the nearest even integer
        assertBitEquals("tie 3/2", -1.0, GWTMath.IEEEremainder(3.0, 2.0));
        assertBitEquals("tie 5/2", 1.0, GWTMath.IEEEremainder(5.0, 2.0));
        assertBitEquals("tie -3/2", 1.0, GWTMath.IEEEremainder(-3.0, 2.0));
        // x - y * rint(x / y) would overflow or lose the remainder
        assertBitEquals("huge quotient", 0.5, GWTMath.IEEEremainder(Double.MAX_VALUE, 1.5));
        assertBitEquals("huge negative quotient", 1.0, GWTMath.IEEEremainder(-Double.MAX_VALUE, 3.0));
        assertBitEquals("2^52 / 1.5", -0.5, GWTMath.IEEEremainder(0x1p52, 1.5));
        assertBitEquals("inexact product", 1.6653345369377348E-16,
                        GWTMath.IEEEremainder(1.5, 0.49999999999999994));
    }

    @Test
    public void testIEEEremainderEdgeCasesMatchJdk() {
        for (double x : SPECIAL_VALUES) {
            for (double y : SPECIAL_VALUES) {
                assertSameAsJdk(x, y);
                assertSameAsJdk(Math.nextUp(x), y);
                assertSameAsJdk(Math.nextDown(x), y);
                assertSameAsJdk(x, Math.nextUp(y));
                assertSameAsJdk(x, Math.nextDown(y));
            }
        }
    }

    @Test
    public void testIEEEremainderTiesMatchJdk() {
        for (int n = -1000; n <= 1000; n++) {
            for (double y : new double[] { 1.0, -1.0, 0.75, -0.75, 1e-310, -1e-310, 3e300, -3e300 }) {
                // exact ties (n + 1/2) * y where representable, and exact multiples
                assertSameAsJdk((n + 0.5) * y, y);
                assertSameAsJdk(n * y, y);
            }
        }
    }

    @Test
    public void testIEEEremainderRandomMatchesJdkAndExact() {
        final Random random = new Random(0x5eedL);
        for (int i = 0; i < 1000000; i++) {
            final double y;
            final double x;
            switch (i % 4) {
            case 0: // fully random bit patterns, including huge quotients and subnormals
                y = randomFiniteDouble(random);
                x = randomFiniteDouble(random);
                break;
            case 1: // small quotients
                y = randomFiniteDouble(random);
                x = y * (random.nextDouble() * 2000 - 1000);
                break;
            case 2: // ordinary magnitudes
                y = (random.nextDouble() - 0.5) * 20;
                x = (random.nextDouble() - 0.5) * 2000;
                break;
            default: // subnormal / tiny range
                y = Double.longBitsToDouble(random.nextLong() & 0x801fffffffffffffL);
                x = Double.longBitsToDouble(random.nextLong() & 0x803fffffffffffffL);
                break;
            }
            assertSameAsJdk(x, y);
            if (i % 16 == 0 && y != 0 && !Double.isInfinite(x)) {
                assertBitEquals("exact IEEEremainder(" + x + ", " + y + ")",
                                exactIEEEremainder(x, y), GWTMath.IEEEremainder(x, y));
            }
        }
    }

    private static double randomFiniteDouble(Random random) {
        double x;
        do {
            x = Double.longBitsToDouble(random.nextLong());
        } while (Double.isNaN(x) || Double.isInfinite(x));
        return x;
    }

    /**
     * Reference IEEE remainder {@code x - y * n} with {@code n} the integer nearest
     * to {@code x / y} (ties to even), computed exactly.
     */
    private static double exactIEEEremainder(double x, double y) {
        final BigDecimal bx = new BigDecimal(x);
        final BigDecimal by = new BigDecimal(y);
        final BigDecimal n = bx.divide(by, 0, RoundingMode.HALF_EVEN);
        // the remainder is exactly representable as a double
        final double r = bx.subtract(by.multiply(n)).doubleValue();
        return r == 0 ? Math.copySign(0.0, x) : r;
    }

}
