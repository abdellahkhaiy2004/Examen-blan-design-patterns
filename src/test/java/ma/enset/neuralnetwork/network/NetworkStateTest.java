package ma.enset.neuralnetwork.network;

import ma.enset.neuralnetwork.SecuredTestSupport;
import ma.enset.neuralnetwork.builder.NeuralNetworkBuilder;
import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.activation.Sigmoid;
import ma.enset.neuralnetwork.layer.HiddenLayer;
import ma.enset.neuralnetwork.observer.EventType;
import ma.enset.neuralnetwork.observer.NetworkEvent;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NetworkStateTest extends SecuredTestSupport {

    private static final double[][] X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    private static final double[][] Y = {{0}, {1}, {1}, {1}};

    private NeuralNetwork network;
    private final List<NetworkEvent> events = new ArrayList<>();

    @BeforeEach
    void setUp() {
        network = NeuralNetworkBuilder.create("or").inputLayer(2).hiddenLayer(3, "sigmoid")
                .outputLayer(1, "sigmoid").build();
        network.subscribe(e -> {
            if (e.type() == EventType.STATE_CHANGED) {
                events.add(e);
            }
        });
    }

    @Test
    void initialStateIsConstruction() {
        assertInstanceOf(ConstructionState.class, network.getState());
    }

    @Test
    void predictIsForbiddenBeforeTraining() {
        IllegalStateException e = assertThrows(IllegalStateException.class, () -> network.predict(new double[]{1, 0}));
        assertTrue(e.getMessage().contains("CONSTRUCTION"));
    }

    @Test
    void fitGoesThroughTrainingToTrained() {
        network.fit(X, Y, 10);
        assertInstanceOf(TrainedState.class, network.getState());
        assertEquals(2, events.size());
        assertEquals("CONSTRUCTION", events.get(0).oldState());
        assertEquals("TRAINING", events.get(0).newState());
        assertEquals("TRAINED", events.get(1).newState());
        assertEquals(1, network.predict(new double[]{1, 0}).length);
    }

    @Test
    void operationsAreRefusedDuringTraining() {
        network.subscribe(e -> {
            if (e.type() == EventType.EPOCH_COMPLETED && e.epoch() == 1) {
                assertInstanceOf(TrainingState.class, network.getState());
                assertThrows(IllegalStateException.class, () -> network.predict(new double[]{1, 0}));
                assertThrows(IllegalStateException.class, () -> network.train(X, Y, 1));
            }
        });
        network.fit(X, Y, 2);
    }

    @Test
    void architectureIsFrozenOnceTrainedUntilReset() {
        network.fit(X, Y, 5);
        HiddenLayer extra = new HiddenLayer("extra");
        extra.addNeuron(new Neuron("x", new Sigmoid(), 0));
        assertThrows(IllegalStateException.class, () -> network.addLayer(extra));
        network.reset();
        assertInstanceOf(ConstructionState.class, network.getState());
        assertThrows(IllegalStateException.class, () -> network.predict(new double[]{1, 0}));
    }

    @Test
    void trainedNetworkCanBeRetrained() {
        network.fit(X, Y, 5);
        network.train(X, Y, 5);
        assertEquals(List.of("TRAINING", "TRAINED", "TRAINING", "TRAINED"),
                events.stream().map(NetworkEvent::newState).toList());
    }

    @Test
    void failedTrainingRestoresPreviousState() {
        assertThrows(IllegalArgumentException.class, () -> network.fit(X, new double[][]{{1}}, 5));
        assertInstanceOf(ConstructionState.class, network.getState());
    }

    @Test
    void fitRequiresAnOutputLayer() {
        NeuralNetwork incomplete = new NeuralNetwork("incomplete");
        assertThrows(IllegalStateException.class, () -> incomplete.fit(X, Y, 1));
    }
}
