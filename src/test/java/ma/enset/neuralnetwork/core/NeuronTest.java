package ma.enset.neuralnetwork.core;

import ma.enset.neuralnetwork.activation.Identity;
import ma.enset.neuralnetwork.activation.Sigmoid;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NeuronTest {

    @Test
    void computesWeightedSumPlusBias() {
        Neuron x1 = new Neuron("01", new Identity(), 0);
        Neuron x2 = new Neuron("02", new Identity(), 0);
        Neuron n = new Neuron("11", new Identity(), 0.5);
        Connection.link(x1, n, 0.2);
        Connection.link(x2, n, 0.4);
        x1.setInput(1.0);
        x2.setInput(2.0);

        assertEquals(0.2 * 1 + 0.4 * 2 + 0.5, n.computeSum(), 1e-12);
        assertEquals(1.5, n.activate(), 1e-12);
    }

    @Test
    void activationStrategyCanBeChangedAtRuntime() {
        Neuron n = new Neuron("11", new Identity(), 0);
        n.setInput(0);
        n.computeSum();
        assertEquals(0, n.activate());
        n.setActivationFunction(new Sigmoid());
        assertEquals(0.5, n.activate(), 1e-12);
    }

    @Test
    void connectionIsRegisteredOnBothNeurons() {
        Neuron a = new Neuron("01", new Identity(), 0);
        Neuron b = new Neuron("11", new Identity(), 0);
        Connection c = Connection.link(a, b, 0.3);
        assertSame(c, a.getOutgoing().get(0));
        assertSame(c, b.getIncoming().get(0));
        assertSame(a, c.getSource());
        assertSame(b, c.getDestination());
    }

    @Test
    void weightMustBeBetweenZeroAndOne() {
        Neuron a = new Neuron("01", new Identity(), 0);
        Neuron b = new Neuron("11", new Identity(), 0);
        assertThrows(IllegalArgumentException.class, () -> new Connection(a, b, 1.5));
        assertThrows(IllegalArgumentException.class, () -> new Connection(a, b, -0.1));
        Connection c = new Connection(a, b, 0.5);
        c.setWeight(3);
        assertEquals(1.0, c.getWeight());
        c.setWeight(-3);
        assertEquals(0.0, c.getWeight());
    }
}
