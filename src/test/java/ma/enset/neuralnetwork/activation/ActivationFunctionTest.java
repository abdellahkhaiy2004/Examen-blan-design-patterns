package ma.enset.neuralnetwork.activation;

import ma.enset.neuralnetwork.activation.legacy.LegacyActivationAdapter;
import ma.enset.neuralnetwork.activation.legacy.LegacyStepFunction;
import ma.enset.neuralnetwork.activation.legacy.LegacyTanhFunction;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

class ActivationFunctionTest {

    @Test
    void sigmoidMatchesFormula() {
        Sigmoid sigmoid = new Sigmoid();
        assertEquals(0.5, sigmoid.apply(0), 1e-12);
        assertEquals(1 / (1 + Math.exp(-2)), sigmoid.apply(2), 1e-12);
        assertEquals(0.25, sigmoid.derivative(0), 1e-12);
    }

    @Test
    void identityAndReluAndTanh() {
        assertEquals(-3.5, new Identity().apply(-3.5));
        assertEquals(0, new ReLU().apply(-2));
        assertEquals(2, new ReLU().apply(2));
        assertEquals(Math.tanh(0.7), new Tanh().apply(0.7), 1e-12);
    }

    @Test
    void softmaxReturnsProbabilities() {
        double[] p = new SoftMax().apply(new double[]{1, 2, 3});
        assertEquals(1.0, Arrays.stream(p).sum(), 1e-12);
        assertTrue(p[2] > p[1] && p[1] > p[0]);
        assertTrue(new SoftMax().isVectorial());
    }

    @Test
    void softmaxIsStableForLargeValues() {
        double[] p = new SoftMax().apply(new double[]{1000, 1000});
        assertEquals(0.5, p[0], 1e-12);
    }

    @Test
    void adapterMakesLegacyFunctionUsableByNeurons() {
        ActivationFunction adapted = new LegacyActivationAdapter(new LegacyTanhFunction());
        assertEquals(Math.tanh(0.5), adapted.apply(0.5), 1e-6);
        assertEquals(1 - Math.pow(Math.tanh(0.5), 2), adapted.derivative(0.5), 1e-6);
        assertEquals("Legacy[OLD_TANH]", adapted.name());

        ActivationFunction step = new LegacyActivationAdapter(new LegacyStepFunction(0.5f));
        assertEquals(1.0, step.apply(0.8));
        assertEquals(0.0, step.apply(0.2));
    }

    @Test
    void factoryCreatesAndSharesFunctions() {
        assertInstanceOf(Sigmoid.class, ActivationFunctionFactory.create("SIGMOID"));
        assertSame(ActivationFunctionFactory.create("relu"), ActivationFunctionFactory.create("relu"));
        assertInstanceOf(LegacyActivationAdapter.class, ActivationFunctionFactory.create("legacy-tanh"));
        assertThrows(IllegalArgumentException.class, () -> ActivationFunctionFactory.create("unknown"));
    }

    @Test
    void factoryIsOpenForExtension() {
        ActivationFunctionFactory.register("square", () -> new ActivationFunction() {
            public double apply(double x) {
                return x * x;
            }

            public String name() {
                return "Square";
            }
        });
        assertEquals(9, ActivationFunctionFactory.create("square").apply(3));
    }
}
