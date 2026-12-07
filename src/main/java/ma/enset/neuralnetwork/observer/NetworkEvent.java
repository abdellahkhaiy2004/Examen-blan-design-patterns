package ma.enset.neuralnetwork.observer;

import ma.enset.neuralnetwork.network.NeuralNetwork;

import java.time.LocalDateTime;

/** Événement transmis aux observateurs du réseau. */
public record NetworkEvent(EventType type, NeuralNetwork source, String oldState, String newState,
                           int epoch, double loss, LocalDateTime time) {

    public static NetworkEvent stateChanged(NeuralNetwork source, String oldState, String newState) {
        return new NetworkEvent(EventType.STATE_CHANGED, source, oldState, newState, 0, Double.NaN, LocalDateTime.now());
    }

    public static NetworkEvent epochCompleted(NeuralNetwork source, int epoch, double loss) {
        String state = source.getStateName();
        return new NetworkEvent(EventType.EPOCH_COMPLETED, source, state, state, epoch, loss, LocalDateTime.now());
    }
}
