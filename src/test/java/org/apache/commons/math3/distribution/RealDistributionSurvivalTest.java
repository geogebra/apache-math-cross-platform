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

import java.util.ArrayList;
import java.util.List;

import org.apache.commons.math3.exception.OutOfRangeException;
import org.apache.commons.math3.random.EmpiricalDistribution;
import org.apache.commons.math3.random.Well19937c;
import org.junit.Assert;
import org.junit.Test;

/**
 * Checks {@link RealDistribution#survivalProbability(double)} and
 * {@link RealDistribution#inverseSurvivalProbability(double)} against
 * {@code cumulativeProbability} and {@code inverseCumulativeProbability}
 * for every {@link RealDistribution} of the library, whether it uses the
 * defaults of {@link AbstractRealDistribution} or overrides them.
 */
public class RealDistributionSurvivalTest {

    /** Probabilities of the grid; none is a jump of the enumerated distribution. */
    private static final double[] PROBABILITIES = {
        0.001, 0.05, 0.2, 0.5, 0.75, 0.95, 0.999
    };

    /** One instance of each real distribution class. */
    private static List<RealDistribution> distributions() {
        final List<RealDistribution> list = new ArrayList<RealDistribution>();
        list.add(new BetaDistribution(2, 5));
        list.add(new CauchyDistribution(1.2, 2.1));
        list.add(new ChiSquaredDistribution(5));
        list.add(new ConstantRealDistribution(1.5));
        list.add(new EnumeratedRealDistribution(new double[] {-1, 0, 1, 2.5},
                                                new double[] {0.1, 0.2, 0.3, 0.4}));
        list.add(new ExponentialDistribution(2));
        list.add(new FDistribution(5, 7));
        list.add(new GammaDistribution(2.5, 1.5));
        list.add(new GumbelDistribution(0.5, 2));
        list.add(new LaplaceDistribution(0, 1.5));
        list.add(new LevyDistribution(0.5, 1.2));
        list.add(new LogNormalDistribution(0.3, 0.8));
        list.add(new LogisticDistribution(1, 0.5));
        list.add(new NakagamiDistribution(1.5, 2));
        list.add(new NormalDistribution(1, 2));
        list.add(new ParetoDistribution(1.5, 3));
        list.add(new TDistribution(4.5));
        list.add(new TriangularDistribution(-1, 0.5, 3));
        list.add(new UniformRealDistribution(-2, 3));
        list.add(new WeibullDistribution(1.5, 2));
        final EmpiricalDistribution empirical = new EmpiricalDistribution(20);
        final Well19937c rng = new Well19937c(1234567L);
        final double[] data = new double[1000];
        for (int i = 0; i < data.length; i++) {
            data[i] = rng.nextGaussian();
        }
        empirical.load(data);
        list.add(empirical);
        return list;
    }

    @Test
    public void testSurvivalPlusCumulativeIsOne() {
        for (final RealDistribution dist : distributions()) {
            final String name = dist.getClass().getSimpleName();
            for (final double p : PROBABILITIES) {
                final double x = dist.inverseCumulativeProbability(p);
                final double sum = dist.survivalProbability(x) + dist.cumulativeProbability(x);
                Assert.assertEquals(name + " x=" + x, 1.0, sum, 1e-14);
            }
            final double lower = dist.getSupportLowerBound();
            // LevyDistribution returns a NaN cdf below its support.
            if (!Double.isInfinite(lower) && dist.cumulativeProbability(lower - 1) == 0) {
                Assert.assertEquals(name + " sf below the support",
                                    1.0, dist.survivalProbability(lower - 1), 0.0);
            }
            final double upper = dist.getSupportUpperBound();
            if (!Double.isInfinite(upper)) {
                Assert.assertEquals(name + " sf at the upper bound",
                                    0.0, dist.survivalProbability(upper), 0.0);
            }
        }
    }

    @Test
    public void testInverseSurvivalMatchesInverseCumulative() {
        for (final RealDistribution dist : distributions()) {
            final String name = dist.getClass().getSimpleName();
            final double accuracy = dist instanceof AbstractRealDistribution ?
                ((AbstractRealDistribution) dist).getSolverAbsoluteAccuracy() : 0;
            for (final double p : PROBABILITIES) {
                final double expected = dist.inverseCumulativeProbability(1 - p);
                final double actual = dist.inverseSurvivalProbability(p);
                // Both may come from a root search to within the solver accuracy.
                final double tol = 2 * accuracy + 1e-12 * Math.abs(expected);
                Assert.assertEquals(name + " p=" + p, expected, actual, tol);
            }
        }
    }

    @Test
    public void testInverseSurvivalRoundTrip() {
        for (final RealDistribution dist : distributions()) {
            final String name = dist.getClass().getSimpleName();
            if (dist instanceof ConstantRealDistribution ||
                dist instanceof EnumeratedRealDistribution) {
                // No continuous survival function to invert.
                continue;
            }
            final double accuracy = ((AbstractRealDistribution) dist).getSolverAbsoluteAccuracy();
            for (final double p : PROBABILITIES) {
                final double x = dist.inverseCumulativeProbability(p);
                final double sf = dist.survivalProbability(x);
                final double back = dist.inverseSurvivalProbability(sf);
                final double tol = 2 * accuracy + 1e-12 * Math.abs(x);
                if (Math.abs(back - x) > tol && dist instanceof EmpiricalDistribution) {
                    // The empirical cdf has plateaus but reports a connected
                    // support, so any point of the plateau is a valid root.
                    Assert.assertEquals(name + " x=" + x, sf, dist.survivalProbability(back), 0.0);
                    continue;
                }
                Assert.assertEquals(name + " x=" + x, x, back, tol);
            }
        }
    }

    @Test
    public void testInverseSurvivalBounds() {
        for (final RealDistribution dist : distributions()) {
            final String name = dist.getClass().getSimpleName();
            Assert.assertEquals(name, dist.getSupportUpperBound(),
                                dist.inverseSurvivalProbability(0), 0.0);
            Assert.assertEquals(name, dist.getSupportLowerBound(),
                                dist.inverseSurvivalProbability(1), 0.0);
            for (final double p : new double[] {-0.1, 1.1}) {
                try {
                    dist.inverseSurvivalProbability(p);
                    Assert.fail(name + " p=" + p);
                } catch (OutOfRangeException e) {
                    // expected
                }
            }
        }
    }
}
