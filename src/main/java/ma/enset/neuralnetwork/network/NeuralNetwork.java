package ma.enset.neuralnetwork.network;

import ma.enset.neuralnetwork.activation.ActivationFunction;
import ma.enset.neuralnetwork.core.Connection;
import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.init.RandomWeightInitializer;
import ma.enset.neuralnetwork.init.WeightInitializer;
import ma.enset.neuralnetwork.layer.Layer;
import ma.enset.neuralnetwork.layer.LayerType;
import ma.enset.neuralnetwork.observer.NetworkEvent;
import ma.enset.neuralnetwork.observer.NetworkObserver;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.Secured;
import ma.enset.neuralnetwork.training.BackPropagationTrainer;
import ma.enset.neuralnetwork.training.TrainingReport;
import ma.enset.neuralnetwork.training.TrainingStrategy;
import ma.enset.neuralnetwork.visitor.NetworkVisitor;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.UnaryOperator;

/**
 * Réseau de neurones : contexte du pattern State et sujet du pattern Observer.
 */
public class NeuralNetwork {

    private final String name;
    private final List<Layer> layers = new ArrayList<>();
    private final List<NetworkObserver> observers = new CopyOnWriteArrayList<>();
    private NetworkState state = new ConstructionState();
    private TrainingStrategy trainingStrategy = new BackPropagationTrainer(0.5);
    private WeightInitializer weightInitializer = new RandomWeightInitializer(42);
    private TrainingReport lastReport;

    public NeuralNetwork(String name) {
        this.name = name;
    }

    // ---------------------------------------------------------------- API publique

    @Secured({Role.DATA_SCIENTIST})
    public void addLayer(Layer layer) {
        state.addLayer(this, layer);
    }

    /** Valide l'architecture puis lance l'entraînement (Construction -> Training -> Trained). */
    @Secured({Role.DATA_SCIENTIST})
    public TrainingReport fit(double[][] inputs, double[][] targets, int epochs) {
        validateArchitecture();
        return train(inputs, targets, epochs);
    }

    @Secured({Role.DATA_SCIENTIST})
    public TrainingReport train(double[][] inputs, double[][] targets, int epochs) {
        return state.train(this, inputs, targets, epochs);
    }

    @Secured({Role.USER, Role.DATA_SCIENTIST})
    public double[] predict(double[] input) {
        return state.predict(this, input);
    }

    @Secured({Role.DATA_SCIENTIST})
    public void reset() {
        state.reset(this);
    }

    /** Rattache dynamiquement une fonctionnalité (décorateur) à la couche d'indice donné. */
    @Secured({Role.DATA_SCIENTIST})
    public Layer decorateLayer(int index, UnaryOperator<Layer> decorator) {
        requireConfigurable("decorateLayer");
        Layer decorated = decorator.apply(layers.get(index));
        layers.set(index, decorated);
        return decorated;
    }

    /** Change la stratégie d'activation de tous les neurones d'une couche. */
    @Secured({Role.DATA_SCIENTIST})
    public void setActivationFunction(int layerIndex, ActivationFunction function) {
        requireConfigurable("setActivationFunction");
        Layer layer = layers.get(layerIndex);
        if (layer.getType() == LayerType.INPUT) {
            throw new IllegalArgumentException("La couche d'entrée n'a pas de fonction d'activation");
        }
        for (Neuron n : layer.getNeurons()) {
            n.setActivationFunction(function);
        }
    }

    public void subscribe(NetworkObserver observer) {
        observers.add(observer);
    }

    public void unsubscribe(NetworkObserver observer) {
        observers.remove(observer);
    }

    public void accept(NetworkVisitor visitor) {
        visitor.visitNetwork(this);
        for (Layer layer : layers) {
            layer.accept(visitor);
        }
    }

    // ------------------------------------------------- opérations appelées par les états

    void doAddLayer(Layer layer) {
        if (layer.size() == 0) {
            throw new IllegalArgumentException("Une couche doit contenir au moins un neurone");
        }
        if (layers.isEmpty() && layer.getType() != LayerType.INPUT) {
            throw new IllegalArgumentException("La première couche doit être une couche d'entrée");
        }
        if (!layers.isEmpty()) {
            Layer previous = layers.get(layers.size() - 1);
            if (layer.getType() == LayerType.INPUT) {
                throw new IllegalArgumentException("Le réseau a déjà une couche d'entrée");
            }
            if (previous.getType() == LayerType.OUTPUT) {
                throw new IllegalArgumentException("Aucune couche ne peut suivre la couche de sortie");
            }
            connectFully(previous, layer);
        }
        layers.add(layer);
    }

    private void connectFully(Layer from, Layer to) {
        for (Neuron destination : to.getNeurons()) {
            for (Neuron source : from.getNeurons()) {
                Connection.link(source, destination, weightInitializer.nextWeight());
            }
        }
    }

    void validateArchitecture() {
        if (layers.size() < 2) {
            throw new IllegalStateException("Le réseau doit avoir au moins une couche d'entrée et une couche de sortie");
        }
        if (layers.get(layers.size() - 1).getType() != LayerType.OUTPUT) {
            throw new IllegalStateException("La dernière couche doit être une couche de sortie");
        }
    }

    TrainingReport runTraining(double[][] inputs, double[][] targets, int epochs) {
        validateData(inputs, targets, epochs);
        NetworkState previous = state;
        changeState(new TrainingState());
        try {
            lastReport = trainingStrategy.train(Collections.unmodifiableList(layers), this::forward,
                    inputs, targets, epochs,
                    (epoch, loss) -> notifyObservers(NetworkEvent.epochCompleted(this, epoch, loss)));
            changeState(new TrainedState());
            return lastReport;
        } catch (RuntimeException e) {
            changeState(previous);
            throw e;
        }
    }

    private void validateData(double[][] inputs, double[][] targets, int epochs) {
        if (inputs == null || targets == null || inputs.length == 0 || inputs.length != targets.length) {
            throw new IllegalArgumentException("Données d'entraînement invalides");
        }
        int in = layers.get(0).size();
        int out = layers.get(layers.size() - 1).size();
        for (int i = 0; i < inputs.length; i++) {
            if (inputs[i].length != in || targets[i].length != out) {
                throw new IllegalArgumentException("Échantillon " + i + " : dimensions attendues " + in + " -> " + out);
            }
        }
        if (epochs <= 0) {
            throw new IllegalArgumentException("Le nombre d'époques doit être positif");
        }
    }

    /** Propagation avant à travers toutes les couches (éventuellement décorées). */
    double[] forward(double[] input) {
        double[] values = input;
        for (Layer layer : layers) {
            values = layer.forward(values);
        }
        return values;
    }

    void changeState(NetworkState newState) {
        NetworkState old = state;
        state = newState;
        notifyObservers(NetworkEvent.stateChanged(this, old.name(), newState.name()));
    }

    private void notifyObservers(NetworkEvent event) {
        for (NetworkObserver o : observers) {
            o.update(event);
        }
    }

    private void requireConfigurable(String operation) {
        if (!state.allowsConfiguration()) {
            throw new IllegalStateException(operation + "() impossible dans l'état " + state.name());
        }
    }

    // ---------------------------------------------------------------- accesseurs

    public String getName() {
        return name;
    }

    public NetworkState getState() {
        return state;
    }

    public String getStateName() {
        return state.name();
    }

    public List<Layer> getLayers() {
        return Collections.unmodifiableList(layers);
    }

    public Layer getLayer(int index) {
        return layers.get(index);
    }

    public TrainingReport getLastReport() {
        return lastReport;
    }

    public TrainingStrategy getTrainingStrategy() {
        return trainingStrategy;
    }

    public void setTrainingStrategy(TrainingStrategy trainingStrategy) {
        requireConfigurable("setTrainingStrategy");
        this.trainingStrategy = trainingStrategy;
    }

    public WeightInitializer getWeightInitializer() {
        return weightInitializer;
    }

    public void setWeightInitializer(WeightInitializer weightInitializer) {
        this.weightInitializer = weightInitializer;
    }
}
