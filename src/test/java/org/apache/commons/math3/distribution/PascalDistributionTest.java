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
import org.junit.Test;

/**
 * Test cases for PascalDistribution.
 * Extends IntegerDistributionAbstractTest.  See class javadoc for
 * IntegerDistributionAbstractTest for details.
 *
 */
public class PascalDistributionTest extends IntegerDistributionAbstractTest {

    // --------------------- Override tolerance  --------------
    protected double defaultTolerance = NormalDistribution.DEFAULT_INVERSE_ABSOLUTE_ACCURACY;
    @Override
    public void setUp() {
        super.setUp();
        setTolerance(defaultTolerance);
    }

    //-------------- Implementations for abstract methods -----------------------

    /** Creates the default discrete distribution instance to use in tests. */
    @Override
    public IntegerDistribution makeDistribution() {
        return new PascalDistribution(10,0.70);
    }

    /** Creates the default probability density test input values */
    @Override
    public int[] makeDensityTestPoints() {
      return new int[] {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    }

    /** Creates the default probability density test expected values */
    @Override
    public double[] makeDensityTestValues() {
      return new double[] {0, 0.0282475249, 0.0847425747, 0.139825248255, 0.167790297906, 0.163595540458,
              0.137420253985, 0.103065190489, 0.070673273478, 0.0450542118422, 0.0270325271053,
              0.0154085404500, 0.0084046584273};
    }

    /** Creates the default cumulative probability density test input values */
    @Override
    public int[] makeCumulativeTestPoints() {
      return makeDensityTestPoints();
    }

    /** Creates the default cumulative probability density test expected values */
    @Override
    public double[] makeCumulativeTestValues() {
      return new double[] {0, 0.0282475249, 0.1129900996, 0.252815347855, 0.420605645761, 0.584201186219,
              0.721621440204, 0.824686630693, 0.895359904171, 0.940414116013, 0.967446643119,
              0.982855183569, 0.991259841996};
        }

    /** Creates the default inverse cumulative probability test input values */
    @Override
    public double[] makeInverseCumulativeTestPoints() {
      return new double[] {0.0, 0.001, 0.010, 0.025, 0.050, 0.100, 0.999,
          0.990, 0.975, 0.950, 0.900, 1.0};
        }

    /** Creates the default inverse cumulative probability density test expected values */
    @Override
    public int[] makeInverseCumulativeTestValues() {
      return new int[] {0, 0, 0, 0, 1, 1, 14, 11, 10, 9, 8, Integer.MAX_VALUE};
    }

    //----------------- Additional test cases ---------------------------------

    /** Test degenerate case p = 0   */
    @Test
    public void testDegenerate0() {
        setDistribution(new PascalDistribution(5, 0.0d));
        setCumulativeTestPoints(new int[] {-1, 0, 1, 5, 10 });
        setCumulativeTestValues(new double[] {0d, 0d, 0d, 0d, 0d});
        setDensityTestPoints(new int[] {-1, 0, 1, 10, 11});
        setDensityTestValues(new double[] {0d, 0d, 0d, 0d, 0d});
        setInverseCumulativeTestPoints(new double[] {0.1d, 0.5d});
        setInverseCumulativeTestValues(new int[] {Integer.MAX_VALUE, Integer.MAX_VALUE});
        verifyDensities();
        verifyCumulativeProbabilities();
        verifyInverseCumulativeProbabilities();
    }

    /** Test degenerate case p = 1   */
    @Test
    public void testDegenerate1() {
        setDistribution(new PascalDistribution(5, 1.0d));
        setCumulativeTestPoints(new int[] {-1, 0, 1, 2, 5, 10 });
        setCumulativeTestValues(new double[] {0d, 1d, 1d, 1d, 1d, 1d});
        setDensityTestPoints(new int[] {-1, 0, 1, 2, 5, 10});
        setDensityTestValues(new double[] {0d, 1d, 0d, 0d, 0d, 0d});
        setInverseCumulativeTestPoints(new double[] {0.1d, 0.5d});
        setInverseCumulativeTestValues(new int[] {0, 0});
        verifyDensities();
        verifyCumulativeProbabilities();
        verifyInverseCumulativeProbabilities();
    }

    @Test
    public void testMoments() {
        final double tol = 1e-9;
        PascalDistribution dist;

        dist = new PascalDistribution(10, 0.5);
        Assert.assertEquals(dist.getNumericalMean(), ( 10d * 0.5d ) / 0.5d, tol);
        Assert.assertEquals(dist.getNumericalVariance(), ( 10d * 0.5d ) / (0.5d * 0.5d), tol);

        dist = new PascalDistribution(25, 0.7);
        Assert.assertEquals(dist.getNumericalMean(), ( 25d * 0.3d ) / 0.7d, tol);
        Assert.assertEquals(dist.getNumericalVariance(), ( 25d * 0.3d ) / (0.7d * 0.7d), tol);
    }
    // -------------- survival function (ported from Commons Statistics)

    /** Values from Commons Statistics test.pascal.1.properties. */
    @Test
    public void testSurvivalProbabilityBody() {
        final PascalDistribution dist = new PascalDistribution(10, 0.7);
        verifySurvivalProbabilities(dist,
            new int[] {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
            new double[] {1.0000000000000000000, 0.9717524750999999572, 0.8870099004000000509,
                          0.7471846521450000722, 0.5793943542390000978, 0.4157988137806499784,
                          0.2783785597956361380, 0.1753133693068757160, 0.1046400958288684485,
                          0.0595858839866388185, 0.0325533568813010446, 0.0171448164312584528,
                          0.0087401580039625278},
            1e-14);
        verifyInverseSurvivalProbabilities(dist,
            new double[] {1, 0.999, 0.990, 0.975, 0.950, 0.900, 0.001, 0.010, 0.025, 0.050, 0.100, 0},
            new int[] {0, 0, 0, 0, 1, 1, 14, 11, 10, 9, 8, Integer.MAX_VALUE});
        for (int x = -1; x <= 40; x++) {
            Assert.assertEquals(1.0, dist.survivalProbability(x) + dist.cumulativeProbability(x), 1e-15);
        }
    }

    /**
     * Upper tail values where 1 - cdf loses all digits. Values for x = 47, 52 from
     * Commons Statistics test.pascal.1.properties, the others computed with mpmath
     * (50 digits) as I_{1-p}(x + 1, r) at the exact double p.
     */
    @Test
    public void testSurvivalProbabilityUpperTail() {
        verifySurvivalProbabilities(new PascalDistribution(10, 0.7),
            new int[] {47, 52, 100, 200},
            new double[] {3.1403888119656772712e-17, 1.7075879020163069251e-19,
                          3.010375385360468605e-42, 6.0303632758470541767e-92},
            1e-12);
        verifySurvivalProbabilities(new PascalDistribution(3, 0.1),
            new int[] {10, 100, 300, 1000},
            new double[] {8.6611724520839998339e-1, 1.4967082659166659555e-3,
                          8.1899822905514389538e-12, 8.0480714306856488092e-43},
            1e-12);
    }

    /**
     * Survival values for a small p, where the complement I_{1-p}(x + 1, r)
     * loses the digits of p. Reference values computed with mpmath (50 and 80
     * digits, agreeing) as 1 - I_p(r, x + 1) with a continued fraction at the
     * exact double p.
     */
    @Test
    public void testSurvivalProbabilitySmallP() {
        verifySurvivalProbabilities(new PascalDistribution(3, 1e-9),
            new int[] {1000000, 2000000000},
            new double[] {0.9999999998334572841, 0.67667641537105172595},
            1e-14);
        verifySurvivalProbabilities(new PascalDistribution(1, 1e-20),
            new int[] {2000000000},
            new double[] {0.99999999997999999999},
            1e-15);
    }

    /**
     * The survival function switches between 1 - I_p(r, x + 1) and
     * I_{1-p}(x + 1, r) where p crosses (r + 1) / (r + x + 3); it must not
     * increase across it. (Not tested for p as small as 1e-9 with the switch
     * near x = 2e9: there the fork's regularized beta function, and with it the
     * cdf, loses about (x + 1) * 2^-54 relative accuracy to the rounding of
     * 1 - p, which is larger than the step p between neighbouring values.)
     */
    @Test
    public void testSurvivalProbabilityMonotoneAtSwitchPoint() {
        final int[] r = {1, 3, 10, 100};
        final double[] p = {1e-6, 1e-3, 0.1, 0.5};
        for (final int ri : r) {
            for (final double pi : p) {
                final double switchPoint = (ri + 1) / pi - ri - 3;
                if (switchPoint > 2e9) {
                    continue;
                }
                final PascalDistribution dist = new PascalDistribution(ri, pi);
                final int x0 = (int) switchPoint;
                double previous = dist.survivalProbability(Math.max(0, x0 - 200) - 1);
                for (int x = Math.max(0, x0 - 200); x <= x0 + 200; x++) {
                    final double sf = dist.survivalProbability(x);
                    Assert.assertTrue("r=" + ri + " p=" + pi + " x=" + x, sf <= previous);
                    previous = sf;
                }
            }
        }
    }

    @Test
    public void testSurvivalProbabilitySupportBounds() {
        final PascalDistribution dist = new PascalDistribution(10, 0.7);
        Assert.assertEquals(1.0, dist.survivalProbability(Integer.MIN_VALUE), 0.0);
        Assert.assertEquals(1.0, dist.survivalProbability(-1), 0.0);
        Assert.assertEquals(0.0, dist.survivalProbability(Integer.MAX_VALUE), 0.0);
        // degenerate p = 1: all mass at 0 (Commons Statistics test.pascal.2.properties)
        final PascalDistribution one = new PascalDistribution(5, 1.0);
        Assert.assertEquals(1.0, one.survivalProbability(-1), 0.0);
        Assert.assertEquals(0.0, one.survivalProbability(0), 0.0);
        Assert.assertEquals(0.0, one.survivalProbability(10), 0.0);
        verifyInverseSurvivalProbabilities(one, new double[] {1, 0.9, 0.5}, new int[] {0, 0, 0});
    }

    @Test
    public void testInverseSurvivalProbabilityRoundTrip() {
        final PascalDistribution dist = new PascalDistribution(10, 0.7);
        verifyInverseSurvivalRoundTrip(dist, 0, 500);
        verifyInverseSurvivalDefinition(dist, 1e-20, 1e-100, 1e-300, 0.3, 0.9);
        Assert.assertEquals(47, dist.inverseSurvivalProbability(3.2e-17));
        Assert.assertEquals(48, dist.inverseSurvivalProbability(3.1e-17));
        verifyInverseSurvivalDefinition(new PascalDistribution(3, 0.1), 1e-20, 1e-100, 1e-300);
    }
}
