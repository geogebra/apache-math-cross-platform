/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements. See the NOTICE file distributed with this
 * work for additional information regarding copyright ownership. The ASF
 * licenses this file to You under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0 Unless required by applicable law
 * or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.apache.commons.math3.distribution;

import org.junit.Assert;
import org.junit.Test;

/**
 * Test cases for BinomialDistribution. Extends IntegerDistributionAbstractTest.
 * See class javadoc for IntegerDistributionAbstractTest for details.
 *
 */
public class BinomialDistributionTest extends IntegerDistributionAbstractTest {

    /**
     * Constructor to override default tolerance.
     */
    public BinomialDistributionTest() {
        setTolerance(1e-12);
    }

    // -------------- Implementations for abstract methods
    // -----------------------

    /** Creates the default discrete distribution instance to use in tests. */
    @Override
    public IntegerDistribution makeDistribution() {
        return new BinomialDistribution(10, 0.70);
    }

    /** Creates the default probability density test input values. */
    @Override
    public int[] makeDensityTestPoints() {
        return new int[] { -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    }

    /**
     * Creates the default probability density test expected values.
     * Reference values are from R, version 2.15.3.
     */
    @Override
    public double[] makeDensityTestValues() {
        return new double[] { 0d, 0.0000059049d, 0.000137781d, 0.0014467005,
            0.009001692, 0.036756909, 0.1029193452, 0.200120949, 0.266827932,
            0.2334744405, 0.121060821, 0.0282475249, 0d };
    }

    /** Creates the default cumulative probability density test input values */
    @Override
    public int[] makeCumulativeTestPoints() {
        return makeDensityTestPoints();
    }

    /**
     * Creates the default cumulative probability density test expected values.
     * Reference values are from R, version 2.15.3.
     */
    @Override
    public double[] makeCumulativeTestValues() {
        return new double[] { 0d, 5.9049e-06, 0.0001436859, 0.0015903864, 0.0105920784,  0.0473489874,
            0.1502683326, 0.3503892816, 0.6172172136, 0.8506916541, 0.9717524751, 1d, 1d };
    }

    /** Creates the default inverse cumulative probability test input values */
    @Override
    public double[] makeInverseCumulativeTestPoints() {
        return new double[] { 0, 0.001d, 0.010d, 0.025d, 0.050d, 0.100d,
                0.999d, 0.990d, 0.975d, 0.950d, 0.900d, 1 };
    }

    /**
     * Creates the default inverse cumulative probability density test expected
     * values
     */
    @Override
    public int[] makeInverseCumulativeTestValues() {
        return new int[] { 0, 2, 3, 4, 5, 5, 10, 10, 10, 9, 9, 10 };
    }

    // ----------------- Additional test cases ---------------------------------

    /** Test degenerate case p = 0 */
    @Test
    public void testDegenerate0() {
        BinomialDistribution dist = new BinomialDistribution(5, 0.0d);
        setDistribution(dist);
        setCumulativeTestPoints(new int[] { -1, 0, 1, 5, 10 });
        setCumulativeTestValues(new double[] { 0d, 1d, 1d, 1d, 1d });
        setDensityTestPoints(new int[] { -1, 0, 1, 10, 11 });
        setDensityTestValues(new double[] { 0d, 1d, 0d, 0d, 0d });
        setInverseCumulativeTestPoints(new double[] { 0.1d, 0.5d });
        setInverseCumulativeTestValues(new int[] { 0, 0 });
        verifyDensities();
        verifyCumulativeProbabilities();
        verifyInverseCumulativeProbabilities();
        Assert.assertEquals(dist.getSupportLowerBound(), 0);
        Assert.assertEquals(dist.getSupportUpperBound(), 0);
    }

    /** Test degenerate case p = 1 */
    @Test
    public void testDegenerate1() {
        BinomialDistribution dist = new BinomialDistribution(5, 1.0d);
        setDistribution(dist);
        setCumulativeTestPoints(new int[] { -1, 0, 1, 2, 5, 10 });
        setCumulativeTestValues(new double[] { 0d, 0d, 0d, 0d, 1d, 1d });
        setDensityTestPoints(new int[] { -1, 0, 1, 2, 5, 10 });
        setDensityTestValues(new double[] { 0d, 0d, 0d, 0d, 1d, 0d });
        setInverseCumulativeTestPoints(new double[] { 0.1d, 0.5d });
        setInverseCumulativeTestValues(new int[] { 5, 5 });
        verifyDensities();
        verifyCumulativeProbabilities();
        verifyInverseCumulativeProbabilities();
        Assert.assertEquals(dist.getSupportLowerBound(), 5);
        Assert.assertEquals(dist.getSupportUpperBound(), 5);
    }

    /** Test degenerate case n = 0 */
    @Test
    public void testDegenerate2() {
        BinomialDistribution dist = new BinomialDistribution(0, 0.01d);
        setDistribution(dist);
        setCumulativeTestPoints(new int[] { -1, 0, 1, 2, 5, 10 });
        setCumulativeTestValues(new double[] { 0d, 1d, 1d, 1d, 1d, 1d });
        setDensityTestPoints(new int[] { -1, 0, 1, 2, 5, 10 });
        setDensityTestValues(new double[] { 0d, 1d, 0d, 0d, 0d, 0d });
        setInverseCumulativeTestPoints(new double[] { 0.1d, 0.5d });
        setInverseCumulativeTestValues(new int[] { 0, 0 });
        verifyDensities();
        verifyCumulativeProbabilities();
        verifyInverseCumulativeProbabilities();
        Assert.assertEquals(dist.getSupportLowerBound(), 0);
        Assert.assertEquals(dist.getSupportUpperBound(), 0);
    }

    @Test
    public void testMoments() {
        final double tol = 1e-9;
        BinomialDistribution dist;

        dist = new BinomialDistribution(10, 0.5);
        Assert.assertEquals(dist.getNumericalMean(), 10d * 0.5d, tol);
        Assert.assertEquals(dist.getNumericalVariance(), 10d * 0.5d * 0.5d, tol);

        dist = new BinomialDistribution(30, 0.3);
        Assert.assertEquals(dist.getNumericalMean(), 30d * 0.3d, tol);
        Assert.assertEquals(dist.getNumericalVariance(), 30d * 0.3d * (1d - 0.3d), tol);
    }

    @Test
    public void testMath718() {
        // for large trials the evaluation of ContinuedFraction was inaccurate
        // do a sweep over several large trials to test if the current implementation is
        // numerically stable.

        for (int trials = 500000; trials < 20000000; trials += 100000) {
            BinomialDistribution dist = new BinomialDistribution(trials, 0.5);
            int p = dist.inverseCumulativeProbability(0.5);
            Assert.assertEquals(trials / 2, p);
        }
    }
    // -------------- survival function (ported from Commons Statistics)

    /** Values from Commons Statistics test.binomial.1.properties. */
    @Test
    public void testSurvivalProbabilityBody() {
        final BinomialDistribution dist = new BinomialDistribution(10, 0.7);
        verifySurvivalProbabilities(dist,
            new int[] {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
            new double[] {1.00000000000000000000, 0.99999409509999992451, 0.99985631409999997654,
                          0.99840961360000002323, 0.98940792160000001765, 0.95265101259999995786,
                          0.84973166739999994590, 0.64961071839999995348, 0.38278278639999985256,
                          0.14930834590000002793, 0.02824752489999998728, 0, 0},
            1e-14);
        verifyInverseSurvivalProbabilities(dist,
            new double[] {1, 0.999, 0.990, 0.975, 0.950, 0.900, 0.001, 0.010, 0.025, 0.050, 0.100, 0},
            new int[] {0, 2, 3, 4, 5, 5, 10, 10, 10, 9, 9, 10});
        for (int x = -1; x <= 11; x++) {
            Assert.assertEquals(1.0, dist.survivalProbability(x) + dist.cumulativeProbability(x), 1e-15);
        }
    }

    /**
     * Upper tail values where 1 - cdf loses all digits.
     * Reference values computed with exact rational arithmetic (Python fractions)
     * at the exact double value of p.
     */
    @Test
    public void testSurvivalProbabilityUpperTail() {
        verifySurvivalProbabilities(new BinomialDistribution(1000, 0.01),
            new int[] {5, 10, 15, 20, 50, 100, 200, 500},
            new double[] {9.3386048839274803378e-1, 4.1695919669890182079e-1,
                          4.7870585757947222284e-2, 1.4964815477092436882e-3,
                          1.5556969315542067059e-20, 7.4400449394020799011e-66,
                          8.9287173537649440964e-190, 0 /* 1.8e-705 underflows */},
            1e-12);
        // Commons Statistics test.binomial.3.properties sf.hp values, plus exact values
        verifySurvivalProbabilities(new BinomialDistribution(100, 0.01),
            new int[] {18, 19, 50, 98},
            new double[] {6.112808333635386526e-19, 2.4944165604029183208e-20,
                          6.1028155129924444407e-74, 9.9010000000000204024e-197},
            1e-12);
        verifySurvivalProbabilities(new BinomialDistribution(1000, 0.5),
            new int[] {600, 700, 900, 998},
            new double[] {9.0084127062803582292e-11, 3.7668507235258079483e-38,
                          7.4278180964365051557e-163, 9.3419688212172209787e-299},
            1e-12);
    }

    @Test
    public void testSurvivalProbabilitySupportBounds() {
        final BinomialDistribution dist = new BinomialDistribution(20, 0.3);
        Assert.assertEquals(1.0, dist.survivalProbability(Integer.MIN_VALUE), 0.0);
        Assert.assertEquals(1.0, dist.survivalProbability(-1), 0.0);
        Assert.assertEquals(0.0, dist.survivalProbability(20), 0.0);
        Assert.assertEquals(0.0, dist.survivalProbability(Integer.MAX_VALUE), 0.0);
        // P(X > n - 1) = P(X = n) = p^n
        Assert.assertEquals(dist.probability(20), dist.survivalProbability(19), 1e-14 * dist.probability(20));
        Assert.assertEquals(Math.pow(0.3, 20), dist.survivalProbability(19), 0.0);
        // degenerate cases: p = 0, p = 1, n = 0
        for (int x = -2; x <= 6; x++) {
            Assert.assertEquals(x < 0 ? 1.0 : 0.0, new BinomialDistribution(5, 0.0).survivalProbability(x), 0.0);
            Assert.assertEquals(x < 5 ? 1.0 : 0.0, new BinomialDistribution(5, 1.0).survivalProbability(x), 0.0);
            Assert.assertEquals(x < 0 ? 1.0 : 0.0, new BinomialDistribution(0, 0.01).survivalProbability(x), 0.0);
        }
        // Commons Statistics test.binomial.5/6/7.properties
        verifyInverseSurvivalProbabilities(new BinomialDistribution(5, 1.0),
            new double[] {1, 0.999, 0.5, 0.001, 0}, new int[] {5, 5, 5, 5, 5});
        verifyInverseSurvivalProbabilities(new BinomialDistribution(0, 0.01),
            new double[] {1, 0.5, 0}, new int[] {0, 0, 0});
        verifyInverseSurvivalProbabilities(new BinomialDistribution(5, 0.0),
            new double[] {1, 0.5, 0}, new int[] {0, 0, 0});
    }

    @Test
    public void testInverseSurvivalProbabilityRoundTrip() {
        final BinomialDistribution dist = new BinomialDistribution(1000, 0.01);
        verifyInverseSurvivalRoundTrip(dist, 0, 300);
        verifyInverseSurvivalDefinition(dist, 1e-20, 1e-100, 1e-300, 0.3, 0.9);
        Assert.assertEquals(50, dist.inverseSurvivalProbability(1.6e-20));
        Assert.assertEquals(51, dist.inverseSurvivalProbability(1.5e-20));
        verifyInverseSurvivalRoundTrip(new BinomialDistribution(1000, 0.5), 0, 1000);
    }
}
