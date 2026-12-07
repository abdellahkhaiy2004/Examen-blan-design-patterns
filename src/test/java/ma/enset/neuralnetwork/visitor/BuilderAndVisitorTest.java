package ma.enset.neuralnetwork.visitor;

import ma.enset.neuralnetwork.SecuredTestSupport;
import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.layer.LayerType;
import ma.enset.neuralnetwork.network.NeuralNetwork;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class BuilderAndVisitorTest extends SecuredTestSupport {

    private NeuralNetwork figure() {
        return NeuralNetworkBuilder.create("figure-11.1").inputLayer(3).hiddenLayer(5, "sigmoid")
                .outputLayer(2, "softmax").build();
    }

    @Test
    void builderCreatesFullyConnectedNetworkOfTheFigure() {
        NeuralNetwork nn = figure();
        assertEquals(3, nn.getLayers().size());
        assertEquals(List.of(LayerType.INPUT, LayerType.HIDDEN, LayerType.OUTPUT),
                nn.getLayers().stream().map(l -> l.getType()).toList());
        Neuron hidden = nn.getLayer(1).getNeurons().get(0);
        assertEquals("11", hidden.getId());
        assertEquals(3, hidden.getIncoming().size());
        assertEquals(2, hidden.getOutgoing().size());
        nn.getLayer(1).getNeurons().forEach(n -> n.getIncoming()
                .forEach(c -> assertTrue(c.getWeight() >= 0 && c.getWeight() <= 1)));
    }

    @Test
    void builderRejectsIncompleteArchitecture() {
        assertThrows(IllegalStateException.class, () -> NeuralNetworkBuilder.create("x").hiddenLayer(2, "relu").build());
        assertThrows(IllegalStateException.class, () -> NeuralNetworkBuilder.create("x").inputLayer(2).build());
    }

    @Test
    void summaryVisitorCountsTheStructure() {
        SummaryVisitor visitor = new SummaryVisitor();
        figure().accept(visitor);
        assertEquals(3, visitor.getLayers());
        assertEquals(10, visitor.getNeurons());
        assertEquals(3 * 5 + 5 * 2, visitor.getConnections());
        assertEquals(25 + 7, visitor.getTrainableParameters(3));
        assertTrue(visitor.getReport().contains("CONSTRUCTION"));
    }

    @Test
    void softmaxOutputOfTheFigureSumsToOne() {
        NeuralNetwork nn = figure();
        nn.fit(new double[][]{{0.1, 0.2, 0.3}}, new double[][]{{1, 0}}, 1);
        double[] y = nn.predict(new double[]{0.5, 0.5, 0.5});
        assertEquals(1.0, y[0] + y[1], 1e-12);
    }
}
