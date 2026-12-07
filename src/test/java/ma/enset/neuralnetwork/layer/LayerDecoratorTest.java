package ma.enset.neuralnetwork.layer;

import ma.enset.neuralnetwork.SecuredTestSupport;
import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.init.ConstantWeightInitializer;
import ma.enset.neuralnetwork.layer.decorator.ClippingLayerDecorator;
import ma.enset.neuralnetwork.layer.decorator.StatisticsLayerDecorator;
import ma.enset.neuralnetwork.layer.decorator.TimingLayerDecorator;
import ma.enset.neuralnetwork.network.NeuralNetwork;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LayerDecoratorTest extends SecuredTestSupport {

    private NeuralNetwork network;

    @BeforeEach
    void setUp() {
        network = NeuralNetworkBuilder.create("decorated").inputLayer(2).hiddenLayer(2, "identity")
                .outputLayer(1, "identity").weightInitializer(new ConstantWeightInitializer(1.0, 0)).build();
    }

    @Test
    void decoratorsCanBeStackedDynamically() {
        network.decorateLayer(1, StatisticsLayerDecorator::new);
        network.decorateLayer(1, TimingLayerDecorator::new);
        Layer layer = network.getLayer(1);
        assertInstanceOf(TimingLayerDecorator.class, layer);
        assertEquals("HIDDEN 'hidden-1' (2 neurones, Identity) + Statistics + Timing", layer.describe());
        assertEquals(LayerType.HIDDEN, layer.getType());
        assertEquals(2, layer.size());
    }

    @Test
    void timingAndStatisticsObserveForwardCalls() {
        TimingLayerDecorator timing = new TimingLayerDecorator(new StatisticsLayerDecorator(network.getLayer(0)));
        timing.forward(new double[]{0.2, 0.8});
        timing.forward(new double[]{0.4, 0.6});
        StatisticsLayerDecorator stats = (StatisticsLayerDecorator) timing.getWrapped();
        assertEquals(2, timing.getCalls());
        assertEquals(4, stats.getCount());
        assertEquals(0.5, stats.getMean(), 1e-12);
        assertEquals(0.2, stats.getMin(), 1e-12);
        assertEquals(0.8, stats.getMax(), 1e-12);
    }

    @Test
    void clippingChangesWhatTheNextLayerReceives() {
        network.decorateLayer(1, l -> new ClippingLayerDecorator(l, 0, 1));
        network.fit(new double[][]{{1, 1}}, new double[][]{{2}}, 1);
        // sans clipping la couche cachée vaudrait > 1 ; avec clipping chaque neurone vaut au plus 1
        double[] hidden = network.getLayer(1).getOutputs();
        for (double h : hidden) {
            assertTrue(h <= 1.0);
        }
    }
}
