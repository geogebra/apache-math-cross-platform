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

package org.apache.commons.math3.distribution;

import org.junit.Assert;

/**
 * Assertions shared by the survival function tests of the distributions.
 */
final class SurvivalTestUtils {

    private SurvivalTestUtils() {
    }

    /**
     * Asserts {@code |actual - expected| <= rel * |expected|}.
     */
    static void assertRelative(String msg, double expected, double actual, double rel) {
        if (expected == actual) {
            return;
        }
        final double error = Math.abs(actual - expected) / Math.abs(expected);
        Assert.assertTrue(msg + ": expected " + expected + " but was " + actual +
                          " (relative error " + error + " > " + rel + ")",
                          error <= rel);
    }

    /**
     * Asserts that survival and cumulative probabilities add up to 1 at each point.
     */
    static void assertSurvivalPlusCumulativeIsOne(RealDistribution dist, double[] points, double tol) {
        for (final double x : points) {
            Assert.assertEquals("x=" + x, 1.0,
                                dist.survivalProbability(x) + dist.cumulativeProbability(x), tol);
        }
    }

    /**
     * Asserts that the survival function is non-increasing over the sorted points.
     */
    static void assertNonIncreasing(String msg, RealDistribution dist, double[] points) {
        double previous = dist.survivalProbability(points[0]);
        for (int i = 1; i < points.length; i++) {
            final double sf = dist.survivalProbability(points[i]);
            Assert.assertTrue(msg + ": sf(" + points[i] + ") = " + sf + " > sf(" + points[i - 1] +
                              ") = " + previous, sf <= previous);
            previous = sf;
        }
    }

    /**
     * Returns {@code center * (1 + k * step)} for {@code k = -n..n}.
     */
    static double[] relativeGrid(double center, double step, int n) {
        final double[] x = new double[2 * n + 1];
        for (int k = -n; k <= n; k++) {
            x[k + n] = center * (1 + k * step);
        }
        return x;
    }

    /**
     * Asserts {@code inverseSurvivalProbability(survivalProbability(x)) = x}.
     */
    static void assertRoundTrip(RealDistribution dist, double[] points, double rel, double abs) {
        for (final double x : points) {
            final double p = dist.survivalProbability(x);
            Assert.assertEquals("x=" + x + " p=" + p, x, dist.inverseSurvivalProbability(p),
                                rel * Math.abs(x) + abs);
        }
    }
}
