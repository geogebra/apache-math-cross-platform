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

import org.apache.commons.math3.exception.NotStrictlyPositiveException;
import org.junit.Assert;
import org.junit.Test;

/**
 * Test cases for FDistribution.
 * Extends ContinuousDistributionAbstractTest.  See class javadoc for
 * ContinuousDistributionAbstractTest for details.
 *
 */
public class FDistributionTest extends RealDistributionAbstractTest {

    //-------------- Implementations for abstract methods -----------------------

    /** Creates the default continuous distribution instance to use in tests. */
    @Override
    public FDistribution makeDistribution() {
        return new FDistribution(5.0, 6.0);
    }

    /** Creates the default cumulative probability distribution test input values */
    @Override
    public double[] makeCumulativeTestPoints() {
        // quantiles computed using R version 2.9.2
        return new double[] {0.0346808448626, 0.0937009113303, 0.143313661184, 0.202008445998, 0.293728320107,
                20.8026639595, 8.74589525602, 5.98756512605, 4.38737418741, 3.10751166664};
    }

    /** Creates the default cumulative probability density test expected values */
    @Override
    public double[] makeCumulativeTestValues() {
        return new double[] {0.001, 0.01, 0.025, 0.05, 0.1, 0.999, 0.990, 0.975, 0.950, 0.900};
    }

    /** Creates the default probability density test expected values */
    @Override
    public double[] makeDensityTestValues() {
        return new double[] {0.0689156576706, 0.236735653193, 0.364074131941, 0.481570789649, 0.595880479994,
                0.000133443915657, 0.00286681303403, 0.00969192007502, 0.0242883861471, 0.0605491314658};
    }

    // --------------------- Override tolerance  --------------
    @Override
    public void setUp() {
        super.setUp();
        setTolerance(1e-9);
    }

    //---------------------------- Additional test cases -------------------------

    @Test
    public void testCumulativeProbabilityExtremes() {
        setCumulativeTestPoints(new double[] {-2, 0});
        setCumulativeTestValues(new double[] {0, 0});
        verifyCumulativeProbabilities();
    }

    @Test
    public void testInverseCumulativeProbabilityExtremes() {
        setInverseCumulativeTestPoints(new double[] {0, 1});
        setInverseCumulativeTestValues(new double[] {0, Double.POSITIVE_INFINITY});
        verifyInverseCumulativeProbabilities();
    }

    @Test
    public void testDfAccessors() {
        FDistribution dist = (FDistribution) getDistribution();
        Assert.assertEquals(5d, dist.getNumeratorDegreesOfFreedom(), Double.MIN_VALUE);
        Assert.assertEquals(6d, dist.getDenominatorDegreesOfFreedom(), Double.MIN_VALUE);
    }

    @Test
    public void testPreconditions() {
        try {
            new FDistribution(0, 1);
            Assert.fail("Expecting NotStrictlyPositiveException for df = 0");
        } catch (NotStrictlyPositiveException ex) {
            // Expected.
        }
        try {
            new FDistribution(1, 0);
            Assert.fail("Expecting NotStrictlyPositiveException for df = 0");
        } catch (NotStrictlyPositiveException ex) {
            // Expected.
        }
    }

    @Test
    public void testLargeDegreesOfFreedom() {
        FDistribution fd = new FDistribution(100000, 100000);
        double p = fd.cumulativeProbability(.999);
        double x = fd.inverseCumulativeProbability(p);
        Assert.assertEquals(.999, x, 1.0e-5);
    }

    @Test
    public void testSmallDegreesOfFreedom() {
        FDistribution fd = new FDistribution(1, 1);
        double p = fd.cumulativeProbability(0.975);
        double x = fd.inverseCumulativeProbability(p);
        Assert.assertEquals(0.975, x, 1.0e-5);

        fd = new FDistribution(1, 2);
        p = fd.cumulativeProbability(0.975);
        x = fd.inverseCumulativeProbability(p);
        Assert.assertEquals(0.975, x, 1.0e-5);
    }

    @Test
    public void testMoments() {
        final double tol = 1e-9;
        FDistribution dist;

        dist = new FDistribution(1, 2);
        Assert.assertTrue(Double.isNaN(dist.getNumericalMean()));
        Assert.assertTrue(Double.isNaN(dist.getNumericalVariance()));

        dist = new FDistribution(1, 3);
        Assert.assertEquals(dist.getNumericalMean(), 3d / (3d - 2d), tol);
        Assert.assertTrue(Double.isNaN(dist.getNumericalVariance()));

        dist = new FDistribution(1, 5);
        Assert.assertEquals(dist.getNumericalMean(), 5d / (5d - 2d), tol);
        Assert.assertEquals(dist.getNumericalVariance(), (2d * 5d * 5d * 4d) / 9d, tol);
    }

    @Test
    public void testMath785() {
        // this test was failing due to inaccurate results from ContinuedFraction.

        try {
            double prob = 0.01;
            FDistribution f = new FDistribution(200000, 200000);
            double result = f.inverseCumulativeProbability(prob);
            Assert.assertTrue(result < 1.0);
        } catch (Exception e) {
            Assert.fail("Failing to calculate inverse cumulative probability");
        }
    }

    /**
     * Survival values computed with mpmath at 50 digits as
     * I(m / (m + n x); m / 2, n / 2) at the exact double arguments; the values
     * at 1e6, 4.2e6 and 6.3e6 agree with the Commons Statistics test resource
     * test.f.1.properties.
     */
    @Test
    public void testSurvivalProbability() {
        final FDistribution dist = new FDistribution(5, 6);
        final double[] x = {0.5, 3.107511666638931302, 20.802663959456705101,
                            1e6, 4.2e6, 6.3e6, 1e20};
        final double[] sf = {0.76802718461310653175, 0.09999999999999998967,
                             0.00099999999999999984194, 1.1339943867175134522e-17,
                             1.5306104409634391912e-19, 4.5351438289619201869e-20,
                             1.1339999999999999999e-59};
        for (int i = 0; i < x.length; i++) {
            SurvivalTestUtils.assertRelative("x=" + x[i], sf[i], dist.survivalProbability(x[i]), 1e-13);
        }
        SurvivalTestUtils.assertSurvivalPlusCumulativeIsOne(dist, x, 1e-15);
        Assert.assertEquals(1, dist.survivalProbability(0), 0);
        Assert.assertEquals(1, dist.survivalProbability(-1), 0);
        Assert.assertEquals(0, dist.survivalProbability(Double.POSITIVE_INFINITY), 0);
    }

    /**
     * Survival values below the switch point of the regularized beta function,
     * where m / (m + n x) is close to 1, and in the far tail where n x
     * overflows. Reference values computed with mpmath (50 and 80 digits,
     * agreeing) as 1 - I(z; n / 2, m / 2) with a continued fraction, with
     * z = n x / (m + n x) and 1 - z = m / (m + n x) evaluated separately at
     * the exact double arguments.
     */
    @Test
    public void testSurvivalProbabilityLowerRegionAndOverflow() {
        final double[][] nmx = {{0.02, 1, 1e-20}, {0.02, 1, 1e-10}, {1, 10, 1e-14}, {1, 10, 1e-6},
                                {1e10, 1e-7, 1e300}, {1e10, 1, 1e300}, {1e10, 0.5, 1e300}};
        final double[] sf = {0.40150557303716262628, 0.24654015707930343295,
                             0.99999992217832320679, 0.99922178337474098422,
                             0.99996465014706547348, 7.9788456078291822091e-151,
                             7.8012450216418620304e-76};
        for (int i = 0; i < sf.length; i++) {
            final FDistribution dist = new FDistribution(nmx[i][0], nmx[i][1]);
            SurvivalTestUtils.assertRelative("F(" + nmx[i][0] + ", " + nmx[i][1] + ") x=" + nmx[i][2],
                                             sf[i], dist.survivalProbability(nmx[i][2]), 1e-13);
        }
    }

    /**
     * The survival function switches forms where z = n x / (m + n x) crosses
     * (n / 2 + 1) / ((n + m) / 2 + 2); it must not increase across it.
     */
    @Test
    public void testSurvivalProbabilityMonotoneAtSwitchPoint() {
        final double[] df = {1e-7, 0.02, 1, 3, 100, 1e4};
        for (final double n : df) {
            for (final double m : df) {
                final FDistribution dist = new FDistribution(n, m);
                final double z0 = (0.5 * n + 1) / (2 + 0.5 * m + 0.5 * n);
                final double x0 = m * z0 / (n * (1 - z0));
                SurvivalTestUtils.assertNonIncreasing("F(" + n + ", " + m + ")", dist,
                                                      SurvivalTestUtils.relativeGrid(x0, 1e-5, 100));
            }
        }
    }

    /**
     * For a tiny numerator degrees of freedom almost all mass lies below the
     * smallest positive double: P(X > x) is close to 1 only for x = 0. The
     * inverse must not fail to bracket; the answer is 0 within the solver
     * absolute accuracy.
     */
    @Test
    public void testInverseSurvivalProbabilityTinyNumeratorDegreesOfFreedom() {
        for (final double n : new double[] {1e-7, 1e-8, 1e-9}) {
            final FDistribution dist = new FDistribution(n, 1e10);
            for (final double p : new double[] {1 - 1e-6, 1 - 1e-12}) {
                Assert.assertEquals("n=" + n + " p=" + p, 0, dist.inverseSurvivalProbability(p), 1e-9);
            }
        }
    }

    /**
     * Inverse survival values computed with mpmath at 50 digits by bisection
     * on the survival function for the exact double p.
     */
    @Test
    public void testInverseSurvivalProbability() {
        final FDistribution dist = new FDistribution(5, 6);
        final double[] p = {0.5, 1e-10, 1e-20, 1e-50};
        final double[] x = {0.97653639711392975645, 4838.6358766988257645,
                            10428078.28465932107, 104280799346593491.69};
        for (int i = 0; i < p.length; i++) {
            Assert.assertEquals("p=" + p[i], x[i], dist.inverseSurvivalProbability(p[i]),
                                1e-13 * x[i] + 1e-9);
        }
        Assert.assertEquals(Double.POSITIVE_INFINITY, dist.inverseSurvivalProbability(0), 0);
        Assert.assertEquals(0, dist.inverseSurvivalProbability(1), 0);
        SurvivalTestUtils.assertRoundTrip(dist, new double[] {0.5, 3, 20, 1e6, 1e20}, 1e-13, 1e-9);
    }
}
