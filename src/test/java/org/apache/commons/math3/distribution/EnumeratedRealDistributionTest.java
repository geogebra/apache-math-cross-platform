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

import static org.junit.Assert.assertEquals;

import java.util.ArrayList;
import java.util.List;

import org.apache.commons.math3.exception.DimensionMismatchException;
import org.apache.commons.math3.exception.MathArithmeticException;
import org.apache.commons.math3.exception.NotANumberException;
import org.apache.commons.math3.exception.NotFiniteNumberException;
import org.apache.commons.math3.exception.NotPositiveException;
import org.apache.commons.math3.exception.OutOfRangeException;
import org.apache.commons.math3.random.Well512a;
import org.apache.commons.math3.util.FastMath;
import org.apache.commons.math3.util.Pair;
import org.junit.Assert;
import org.junit.Test;

/**
 * Test class for {@link EnumeratedRealDistribution}.
 *
 */
public class EnumeratedRealDistributionTest {

    /**
     * The distribution object used for testing.
     */
    private final EnumeratedRealDistribution testDistribution;

    /**
     * Creates the default distribution object used for testing.
     */
    public EnumeratedRealDistributionTest() {
        // Non-sorted singleton array with duplicates should be allowed.
        // Values with zero-probability do not extend the support.
        testDistribution = new EnumeratedRealDistribution(
                new double[]{3.0, -1.0, 3.0, 7.0, -2.0, 8.0},
                new double[]{0.2, 0.2, 0.3, 0.3, 0.0, 0.0});
    }

    /**
     * Tests if the {@link EnumeratedRealDistribution} constructor throws
     * exceptions for invalid data.
     */
    @Test
    public void testExceptions() {
        EnumeratedRealDistribution invalid = null;
        try {
            invalid = new EnumeratedRealDistribution(new double[]{1.0, 2.0}, new double[]{0.0});
            Assert.fail("Expected DimensionMismatchException");
        } catch (DimensionMismatchException e) {
        }
        try{
        invalid = new EnumeratedRealDistribution(new double[]{1.0, 2.0}, new double[]{0.0, -1.0});
            Assert.fail("Expected NotPositiveException");
        } catch (NotPositiveException e) {
        }
        try {
            invalid = new EnumeratedRealDistribution(new double[]{1.0, 2.0}, new double[]{0.0, 0.0});
            Assert.fail("Expected MathArithmeticException");
        } catch (MathArithmeticException e) {
        }
        try {
            invalid = new EnumeratedRealDistribution(new double[]{1.0, 2.0}, new double[]{0.0, Double.NaN});
            Assert.fail("Expected NotANumberException");
        } catch (NotANumberException e) {
        }
        try {
            invalid = new EnumeratedRealDistribution(new double[]{1.0, 2.0}, new double[]{0.0, Double.POSITIVE_INFINITY});
            Assert.fail("Expected NotFiniteNumberException");
        } catch (NotFiniteNumberException e) {
        }
        Assert.assertNull("Expected non-initialized DiscreteRealDistribution", invalid);
    }

    /**
     * Tests if the distribution returns proper probability values.
     */
    @Test
    public void testProbability() {
        double[] points = new double[]{-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        double[] results = new double[]{0, 0.2, 0, 0, 0, 0.5, 0, 0, 0, 0.3, 0};
        for (int p = 0; p < points.length; p++) {
            double density = testDistribution.probability(points[p]);
            Assert.assertEquals(results[p], density, 0.0);
        }
    }

    /**
     * Tests if the distribution returns proper density values.
     */
    @Test
    public void testDensity() {
        double[] points = new double[]{-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        double[] results = new double[]{0, 0.2, 0, 0, 0, 0.5, 0, 0, 0, 0.3, 0};
        for (int p = 0; p < points.length; p++) {
            double density = testDistribution.density(points[p]);
            Assert.assertEquals(results[p], density, 0.0);
        }
    }

    /**
     * Tests if the distribution returns proper cumulative probability values.
     */
    @Test
    public void testCumulativeProbability() {
        double[] points = new double[]{-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        double[] results = new double[]{0, 0.2, 0.2, 0.2, 0.2, 0.7, 0.7, 0.7, 0.7, 1.0, 1.0};
        for (int p = 0; p < points.length; p++) {
            double probability = testDistribution.cumulativeProbability(points[p]);
            Assert.assertEquals(results[p], probability, 1e-10);
        }
    }

    @Test
    public void testSurvivalProbability() {
        double[] points = new double[]{-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        double[] results = new double[]{1, 0.8, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3, 0.3, 0, 0};
        for (int p = 0; p < points.length; p++) {
            Assert.assertEquals(results[p], testDistribution.survivalProbability(points[p]), 1e-15);
        }
        // A tiny upper-tail mass that 1 - cumulativeProbability loses.
        final EnumeratedRealDistribution tail = new EnumeratedRealDistribution(
                new double[]{0.0, 1.0}, new double[]{1.0, 1e-20});
        Assert.assertEquals(0.0, 1 - tail.cumulativeProbability(0.0), 0);
        Assert.assertEquals(1e-20, tail.survivalProbability(0.0), 1e-35);
        Assert.assertEquals(0.0, tail.inverseSurvivalProbability(1e-20), 0);
        Assert.assertEquals(1.0, tail.inverseSurvivalProbability(1e-21), 0);
    }

    @Test
    public void testInverseSurvivalProbability() {
        // The singletons are not sorted: the result must not depend on their order.
        double[] p = new double[]{1.0, 0.9, 0.8, 0.75, 0.3, 0.2, 0.0};
        double[] expected = new double[]{-1.0, -1.0, -1.0, 3.0, 3.0, 7.0, 7.0};
        for (int i = 0; i < p.length; i++) {
            Assert.assertEquals("p=" + p[i], expected[i], testDistribution.inverseSurvivalProbability(p[i]), 0);
        }
        try {
            testDistribution.inverseSurvivalProbability(1.5);
            Assert.fail("OutOfRangeException expected");
        } catch (OutOfRangeException e) {
            // expected
        }
    }

    /**
     * n equal masses on 1..n: P(X > n - k) = k / n, so the inverse survival
     * probability at p = k / n is n - k, as the inverse cumulative probability
     * at 1 - p. The masses 1 / n and p are rounded to doubles, so the tail sum
     * can come out an ulp or two above p; that must still count as a tie.
     */
    @Test
    public void testInverseSurvivalProbabilityTies() {
        for (final int n : new int[] {3, 10, 1000, 20000}) {
            final double[] singletons = new double[n];
            final double[] probabilities = new double[n];
            for (int i = 0; i < n; i++) {
                // given in decreasing order
                singletons[i] = n - i;
                probabilities[i] = 1.0 / n;
            }
            final EnumeratedRealDistribution dist =
                new EnumeratedRealDistribution(null, singletons, probabilities);
            for (int k = 0; k <= n; k++) {
                final double p = (double) k / n;
                Assert.assertEquals("n=" + n + " p=" + p, Math.max(1, n - k),
                                    dist.inverseSurvivalProbability(p), 0);
                // between the ties
                if (k < n) {
                    Assert.assertEquals("n=" + n + " p=" + p + "+", n - k,
                                        dist.inverseSurvivalProbability((k + 0.5) / n), 0);
                }
            }
        }
        final double[] singletons = new double[1000];
        final double[] probabilities = new double[1000];
        for (int i = 0; i < 1000; i++) {
            singletons[i] = i + 1;
            probabilities[i] = 1;
        }
        final EnumeratedRealDistribution dist = new EnumeratedRealDistribution(null, singletons, probabilities);
        Assert.assertEquals(700, dist.inverseSurvivalProbability(0.3), 0);
        Assert.assertEquals(700, dist.inverseCumulativeProbability(0.7), 0);
    }

    /**
     * Tests if the distribution returns proper mean value.
     */
    @Test
    public void testGetNumericalMean() {
        Assert.assertEquals(3.4, testDistribution.getNumericalMean(), 1e-10);
    }

    /**
     * Tests if the distribution returns proper variance.
     */
    @Test
    public void testGetNumericalVariance() {
        Assert.assertEquals(7.84, testDistribution.getNumericalVariance(), 1e-10);
    }

    /**
     * Tests if the distribution returns proper lower bound.
     */
    @Test
    public void testGetSupportLowerBound() {
        Assert.assertEquals(-1, testDistribution.getSupportLowerBound(), 0);
    }

    /**
     * Tests if the distribution returns proper upper bound.
     */
    @Test
    public void testGetSupportUpperBound() {
        Assert.assertEquals(7, testDistribution.getSupportUpperBound(), 0);
    }

    /**
     * Tests if the distribution returns properly that the support includes the
     * lower bound.
     */
    @Test
    public void testIsSupportLowerBoundInclusive() {
        Assert.assertTrue(testDistribution.isSupportLowerBoundInclusive());
    }

    /**
     * Tests if the distribution returns properly that the support includes the
     * upper bound.
     */
    @Test
    public void testIsSupportUpperBoundInclusive() {
        Assert.assertTrue(testDistribution.isSupportUpperBoundInclusive());
    }

    /**
     * Tests if the distribution returns properly that the support is connected.
     */
    @Test
    public void testIsSupportConnected() {
        Assert.assertTrue(testDistribution.isSupportConnected());
    }

    /**
     * Tests sampling.
     */
    @Test
    public void testSample() {
        final int n = 1000000;
        testDistribution.reseedRandomGenerator(-334759360); // fixed seed
        final double[] samples = testDistribution.sample(n);
        Assert.assertEquals(n, samples.length);
        double sum = 0;
        double sumOfSquares = 0;
        for (int i = 0; i < samples.length; i++) {
            sum += samples[i];
            sumOfSquares += samples[i] * samples[i];
        }
        Assert.assertEquals(testDistribution.getNumericalMean(),
                sum / n, 1e-2);
        Assert.assertEquals(testDistribution.getNumericalVariance(),
                sumOfSquares / n - Math.pow(sum / n, 2), 1e-2);
    }

    @Test
    public void testIssue942() {
        List<Pair<Object,Double>> list = new ArrayList<Pair<Object, Double>>();
        list.add(new Pair<Object, Double>(new Object() {}, new Double(0)));
        list.add(new Pair<Object, Double>(new Object() {}, new Double(1)));
        Assert.assertEquals(1, new EnumeratedDistribution<Object>(list).sample(1).length);
    }

    @Test
    public void testIssue1065() {
        // Test Distribution for inverseCumulativeProbability
        //
        //         ^
        //         |
        // 1.000   +--------------------------------o===============
        //         |                               3|
        //         |                                |
        //         |                             1o=
        // 0.750   +-------------------------> o==  .
        //         |                          3|  . .
        //         |                   0       |  . .
        // 0.5625  +---------------> o==o======   . .
        //         |                 |  .      .  . .
        //         |                 |  .      .  . .
        //         |                5|  .      .  . .
        //         |                 |  .      .  . .
        //         |             o===   .      .  . .
        //         |             |   .  .      .  . .
        //         |            4|   .  .      .  . .
        //         |             |   .  .      .  . .
        // 0.000   +=============----+--+------+--+-+--------------->
        //                      14  18 21     28 31 33
        //
        // sum  = 4+5+0+3+1+3 = 16

        EnumeratedRealDistribution distribution = new EnumeratedRealDistribution(
                new double[] { 14.0, 18.0, 21.0, 28.0, 31.0, 33.0 },
                new double[] { 4.0 / 16.0, 5.0 / 16.0, 0.0 / 16.0, 3.0 / 16.0, 1.0 / 16.0, 3.0 / 16.0 });

        assertEquals(14.0, distribution.inverseCumulativeProbability(0.0000), 0.0);
        assertEquals(14.0, distribution.inverseCumulativeProbability(0.2500), 0.0);
        assertEquals(33.0, distribution.inverseCumulativeProbability(1.0000), 0.0);

        assertEquals(18.0, distribution.inverseCumulativeProbability(0.5000), 0.0);
        assertEquals(18.0, distribution.inverseCumulativeProbability(0.5624), 0.0);
        assertEquals(28.0, distribution.inverseCumulativeProbability(0.5626), 0.0);
        assertEquals(31.0, distribution.inverseCumulativeProbability(0.7600), 0.0);
        assertEquals(18.0, distribution.inverseCumulativeProbability(0.5625), 0.0);
        assertEquals(28.0, distribution.inverseCumulativeProbability(0.7500), 0.0);
    }

    @Test
    public void testInverseCumulativeProbabilityUnsortedSingletons() {
        EnumeratedRealDistribution distribution = new EnumeratedRealDistribution(
                new double[] {7, 3, -1, 3, -2, 8},
                new double[] {0.25, 0.25, 0.25, 0.25, 0, 0});
        assertEquals(-1, distribution.inverseCumulativeProbability(0), 0);
        assertEquals(-1, distribution.inverseCumulativeProbability(0.25), 0);
        assertEquals(3, distribution.inverseCumulativeProbability(0.5), 0);
        assertEquals(3, distribution.inverseCumulativeProbability(0.75), 0);
        assertEquals(7, distribution.inverseCumulativeProbability(1), 0);
    }

    @Test
    public void testInverseCumulativeProbabilityUnsortedData() {
        EnumeratedRealDistribution distribution = new EnumeratedRealDistribution(
                new double[] {7, 3, -1, 3});
        assertEquals(-1, distribution.inverseCumulativeProbability(0), 0);
        assertEquals(-1, distribution.inverseCumulativeProbability(0.25), 0);
        assertEquals(3, distribution.inverseCumulativeProbability(0.5), 0);
        assertEquals(3, distribution.inverseCumulativeProbability(0.75), 0);
        assertEquals(7, distribution.inverseCumulativeProbability(1), 0);

        // Not part of the upstream test: values whose HashMap iteration order
        // is not sorted.
        distribution = new EnumeratedRealDistribution(new double[] {0.5, 100, -3.25, 2});
        assertEquals(-3.25, distribution.inverseCumulativeProbability(0.25), 0);
        assertEquals(0.5, distribution.inverseCumulativeProbability(0.5), 0);
        assertEquals(2, distribution.inverseCumulativeProbability(0.75), 0);
        assertEquals(100, distribution.inverseCumulativeProbability(1), 0);
    }

    @Test
    public void testInverseCumulativeProbabilityDoesNotChangeSampling() {
        final double[] values = {7, 3, -1, 3};
        EnumeratedRealDistribution distribution =
                new EnumeratedRealDistribution(new Well512a(12345L), values);
        EnumeratedRealDistribution control =
                new EnumeratedRealDistribution(new Well512a(12345L), values);
        distribution.inverseCumulativeProbability(0.5);
        for (int i = 0; i < 100; i++) {
            assertEquals(control.sample(), distribution.sample(), 0);
        }
    }

    @Test
    public void testCreateFromDoubles() {
        final double[] data = new double[] {0, 1, 1, 2, 2, 2};
        EnumeratedRealDistribution distribution = new EnumeratedRealDistribution(data);
        assertEquals(0.5, distribution.probability(2), 0);
        assertEquals(0.5, distribution.cumulativeProbability(1), 0);
    }

    @Test
    public void testQuantileUsesSameAccumulationOrderAsCdf() {
        final EnumeratedRealDistribution distribution = new EnumeratedRealDistribution(
            new double[] {2, 0, 1, 3}, new double[] {1, 2, 3, 1});
        Assert.assertEquals(2, distribution.inverseCumulativeProbability(
            distribution.cumulativeProbability(2)), 0);
    }
}
