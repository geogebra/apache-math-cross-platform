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

import org.apache.commons.math3.exception.OutOfRangeException;
import org.apache.commons.math3.util.FastMath;
import org.junit.Assert;
import org.junit.Test;

/**
 * Test cases for AbstractIntegerDistribution default implementations.
 *
 */
public class AbstractIntegerDistributionTest {
    protected final DiceDistribution diceDistribution = new DiceDistribution();
    protected final double p = diceDistribution.probability(1);

    @Test
    public void testInverseCumulativeProbabilityMethod()
    {
        double precision = 0.000000000000001;
        Assert.assertEquals(1, diceDistribution.inverseCumulativeProbability(0));
        Assert.assertEquals(1, diceDistribution.inverseCumulativeProbability((1d-Double.MIN_VALUE)/6d));
        Assert.assertEquals(2, diceDistribution.inverseCumulativeProbability((1d+precision)/6d));
        Assert.assertEquals(2, diceDistribution.inverseCumulativeProbability((2d-Double.MIN_VALUE)/6d));
        Assert.assertEquals(3, diceDistribution.inverseCumulativeProbability((2d+precision)/6d));
        Assert.assertEquals(3, diceDistribution.inverseCumulativeProbability((3d-Double.MIN_VALUE)/6d));
        Assert.assertEquals(4, diceDistribution.inverseCumulativeProbability((3d+precision)/6d));
        Assert.assertEquals(4, diceDistribution.inverseCumulativeProbability((4d-Double.MIN_VALUE)/6d));
        Assert.assertEquals(5, diceDistribution.inverseCumulativeProbability((4d+precision)/6d));
        Assert.assertEquals(5, diceDistribution.inverseCumulativeProbability((5d-precision)/6d));//Can't use Double.MIN
        Assert.assertEquals(6, diceDistribution.inverseCumulativeProbability((5d+precision)/6d));
        Assert.assertEquals(6, diceDistribution.inverseCumulativeProbability((6d-precision)/6d));//Can't use Double.MIN
        Assert.assertEquals(6, diceDistribution.inverseCumulativeProbability((6d)/6d));
    }

    @Test
    public void testCumulativeProbabilitiesSingleArguments() {
        for (int i = 1; i < 7; i++) {
            Assert.assertEquals(p * i,
                    diceDistribution.cumulativeProbability(i), Double.MIN_VALUE);
        }
        Assert.assertEquals(0.0,
                diceDistribution.cumulativeProbability(0), Double.MIN_VALUE);
        Assert.assertEquals(1.0,
                diceDistribution.cumulativeProbability(7), Double.MIN_VALUE);
    }

    @Test
    public void testCumulativeProbabilitiesRangeArguments() {
        int lower = 0;
        int upper = 6;
        for (int i = 0; i < 2; i++) {
            // cum(0,6) = p(0 < X <= 6) = 1, cum(1,5) = 4/6, cum(2,4) = 2/6
            Assert.assertEquals(1 - p * 2 * i,
                    diceDistribution.cumulativeProbability(lower, upper), 1E-12);
            lower++;
            upper--;
        }
        for (int i = 0; i < 6; i++) {
            Assert.assertEquals(p, diceDistribution.cumulativeProbability(i, i+1), 1E-12);
        }
    }

    @Test
    public void testSurvivalProbabilitiesSingleArguments() {
        // default implementation 1 - cdf
        for (int i = 0; i < 8; i++) {
            Assert.assertEquals(1 - diceDistribution.cumulativeProbability(i),
                    diceDistribution.survivalProbability(i), 0.0);
        }
        Assert.assertEquals(1.0, diceDistribution.survivalProbability(0), 0.0);
        Assert.assertEquals(0.0, diceDistribution.survivalProbability(6), 0.0);
    }

    /** Mirrors AbstractDiscreteDistributionTest.testInverseSurvivalProbabilityMethod of Commons Statistics. */
    @Test
    public void testInverseSurvivalProbabilityMethod() {
        // This must be consistent with its own survival probability
        final double[] sf = new double[6];
        for (int i = 0; i < 6; i++) {
            sf[i] = diceDistribution.survivalProbability(i + 1);
        }
        Assert.assertEquals("Incorrect survival probability at upper bound", 0.0, sf[5], 0.0);
        Assert.assertEquals(1, diceDistribution.inverseSurvivalProbability(1));
        Assert.assertEquals(6, diceDistribution.inverseSurvivalProbability(0));
        for (int i = 0; i < 6; i++) {
            final int x = i + 1;
            Assert.assertEquals(x, diceDistribution.inverseSurvivalProbability(FastMath.nextAfter(sf[i], 1)));
            Assert.assertEquals(x, diceDistribution.inverseSurvivalProbability(sf[i]));
            if (x < 6) {
                Assert.assertEquals(x + 1, diceDistribution.inverseSurvivalProbability(FastMath.nextAfter(sf[i], 0)));
            }
        }
    }

    @Test
    public void testSurvivalGenericConsistency() {
        IntegerDistributionAbstractTest.verifySurvivalProbabilityConsistency(diceDistribution, 0.0);
        IntegerDistributionAbstractTest.verifyInverseSurvivalProbabilityConsistency(diceDistribution);
    }

    @Test(expected = OutOfRangeException.class)
    public void testInverseSurvivalProbabilityBelowZero() {
        diceDistribution.inverseSurvivalProbability(-0.1);
    }

    @Test(expected = OutOfRangeException.class)
    public void testInverseSurvivalProbabilityAboveOne() {
        diceDistribution.inverseSurvivalProbability(1.1);
    }

    /**
     * Mirrors AbstractDiscreteDistributionTest.testInverseCumulativeProbabilityExtremes
     * of Commons Statistics: a lower bound of {@code Integer.MIN_VALUE}.
     */
    @Test
    public void testInverseSurvivalProbabilityExtremes() {
        final AbstractIntegerDistribution dist = new FourPointDistribution(Integer.MIN_VALUE,
                1.5 + Integer.MIN_VALUE, 15.0 / 12);
        Assert.assertEquals(dist.getSupportLowerBound(), dist.inverseSurvivalProbability(1.0));
        Assert.assertEquals(Integer.MIN_VALUE, dist.inverseSurvivalProbability(0.95));
        Assert.assertEquals(Integer.MIN_VALUE + 1, dist.inverseSurvivalProbability(0.65));
        Assert.assertEquals(Integer.MIN_VALUE + 2, dist.inverseSurvivalProbability(0.45));
        Assert.assertEquals(dist.getSupportUpperBound(), dist.inverseSurvivalProbability(0.0));
        // inverse cumulative probability unchanged
        Assert.assertEquals(Integer.MIN_VALUE, dist.inverseCumulativeProbability(0.05));
        Assert.assertEquals(Integer.MIN_VALUE + 1, dist.inverseCumulativeProbability(0.35));
        Assert.assertEquals(Integer.MIN_VALUE + 2, dist.inverseCumulativeProbability(0.55));
    }

    /**
     * Mirrors AbstractDiscreteDistributionTest.testInverseCumulativeProbabilityWithNoMean
     * of Commons Statistics: a NaN mean prevents the Chebyshev bracketing.
     */
    @Test
    public void testInverseSurvivalProbabilityWithNoMean() {
        final AbstractIntegerDistribution dist = new FourPointDistribution(0, Double.NaN, Double.NaN);
        Assert.assertEquals(dist.getSupportLowerBound(), dist.inverseSurvivalProbability(1.0));
        Assert.assertEquals(0, dist.inverseSurvivalProbability(0.95));
        Assert.assertEquals(1, dist.inverseSurvivalProbability(0.65));
        Assert.assertEquals(2, dist.inverseSurvivalProbability(0.45));
        Assert.assertEquals(dist.getSupportUpperBound(), dist.inverseSurvivalProbability(0.0));
    }

    /** Uniform distribution on {lower, ..., lower + 3} using only the default methods. */
    private static class FourPointDistribution extends AbstractIntegerDistribution {
        private static final long serialVersionUID = 1L;
        private final int lower;
        private final double mean;
        private final double variance;

        FourPointDistribution(int lower, double mean, double variance) {
            super(null);
            this.lower = lower;
            this.mean = mean;
            this.variance = variance;
        }

        public double probability(int x) {
            throw new AssertionError();
        }

        public double cumulativeProbability(int x) {
            final long y = (long) x - lower;
            if (y < 0) {
                return 0;
            } else if (y == 0) {
                return 0.25;
            } else if (y == 1) {
                return 0.5;
            } else if (y == 2) {
                return 0.75;
            }
            return 1.0;
        }

        public double getNumericalMean() {
            return mean;
        }

        public double getNumericalVariance() {
            return variance;
        }

        public int getSupportLowerBound() {
            return lower;
        }

        public int getSupportUpperBound() {
            return lower + 3;
        }

        public boolean isSupportConnected() {
            return true;
        }
    }

    /**
     * Simple distribution modeling a 6-sided die
     */
    class DiceDistribution extends AbstractIntegerDistribution {
        public static final long serialVersionUID = 23734213;

        private final double p = 1d/6d;

        public DiceDistribution() {
            super(null);
        }

        public double probability(int x) {
            if (x < 1 || x > 6) {
                return 0;
            } else {
                return p;
            }
        }

        public double cumulativeProbability(int x) {
            if (x < 1) {
                return 0;
            } else if (x >= 6) {
                return 1;
            } else {
                return p * x;
            }
        }

        public double getNumericalMean() {
            return 3.5;
        }

        public double getNumericalVariance() {
            return 70/24;  // E(X^2) - E(X)^2
        }

        public int getSupportLowerBound() {
            return 1;
        }

        public int getSupportUpperBound() {
            return 6;
        }

        public final boolean isSupportConnected() {
            return true;
        }
    }
}
