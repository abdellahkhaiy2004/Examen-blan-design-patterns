package ma.enset.neuralnetwork.builder;

import ma.enset.neuralnetwork.activation.ActivationFunction;
import ma.enset.neuralnetwork.activation.ActivationFunctionFactory;
import ma.enset.neuralnetwork.activation.Identity;
import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.init.RandomWeightInitializer;
import ma.enset.neuralnetwork.init.WeightInitializer;
import ma.enset.neuralnetwork.layer.AbstractLayer;
import ma.enset.neuralnetwork.layer.HiddenLayer;
import ma.enset.neuralnetwork.layer.InputLayer;
import ma.enset.neuralnetwork.layer.OutputLayer;
import ma.enset.neuralnetwork.network.NeuralNetwork;
import ma.enset.neuralnetwork.observer.NetworkObserver;
import ma.enset.neuralnetwork.training.BackPropagationTrainer;
import ma.enset.neuralnetwork.training.TrainingStrategy;

import java.util.ArrayList;
import java.util.List;

/**
 * Builder : construit pas à pas un réseau entièrement connecté.
 * <pre>
 * NeuralNetwork nn = NeuralNetworkBuilder.create("demo")
 *         .inputLayer(3).hiddenLayer(5, "sigmoid").outputLayer(2, "softmax").build();
 * </pre>
 */
public class NeuralNetworkBuilder {

    private record LayerSpec(String kind, int size, ActivationFunction activation) {
    }

    private final String name;
    private final List<LayerSpec> specs = new ArrayList<>();
    private final List<NetworkObserver> observers = new ArrayList<>();
    private WeightInitializer initializer = new RandomWeightInitializer(42);
    private TrainingStrategy trainingStrategy = new BackPropagationTrainer(0.5);

    private NeuralNetworkBuilder(String name) {
        this.name = name;
    }

    public static NeuralNetworkBuilder create(String name) {
        return new NeuralNetworkBuilder(name);
    }

    public NeuralNetworkBuilder inputLayer(int size) {
        specs.add(new LayerSpec("input", size, new Identity()));
        return this;
    }

    public NeuralNetworkBuilder hiddenLayer(int size, String activation) {
        return hiddenLayer(size, ActivationFunctionFactory.create(activation));
    }

    public NeuralNetworkBuilder hiddenLayer(int size, ActivationFunction activation) {
        specs.add(new LayerSpec("hidden", size, activation));
        return this;
    }

    public NeuralNetworkBuilder outputLayer(int size, String activation) {
        return outputLayer(size, ActivationFunctionFactory.create(activation));
    }

    public NeuralNetworkBuilder outputLayer(int size, ActivationFunction activation) {
        specs.add(new LayerSpec("output", size, activation));
        return this;
    }

    public NeuralNetworkBuilder weightInitializer(WeightInitializer initializer) {
        this.initializer = initializer;
        return this;
    }

    public NeuralNetworkBuilder trainingStrategy(TrainingStrategy strategy) {
        this.trainingStrategy = strategy;
        return this;
    }

    public NeuralNetworkBuilder observer(NetworkObserver observer) {
        observers.add(observer);
        return this;
    }

    public NeuralNetwork build() {
        if (specs.isEmpty() || !specs.get(0).kind().equals("input")) {
            throw new IllegalStateException("Le réseau doit commencer par inputLayer()");
        }
        if (!specs.get(specs.size() - 1).kind().equals("output")) {
            throw new IllegalStateException("Le réseau doit se terminer par outputLayer()");
        }
        NeuralNetwork network = new NeuralNetwork(name);
        network.setWeightInitializer(initializer);
        network.setTrainingStrategy(trainingStrategy);
        observers.forEach(network::subscribe);
        int hiddenIndex = 0;
        for (int l = 0; l < specs.size(); l++) {
            LayerSpec spec = specs.get(l);
            AbstractLayer layer = switch (spec.kind()) {
                case "input" -> new InputLayer("input");
                case "hidden" -> new HiddenLayer("hidden-" + (++hiddenIndex));
                default -> new OutputLayer("output");
            };
            for (int j = 0; j < spec.size(); j++) {
                // identifiants comme sur la figure : 01, 02... puis 11, 12... puis 21, 22...
                String id = l + "" + (j + 1);
                double bias = spec.kind().equals("input") ? 0 : initializer.nextBias();
                layer.addNeuron(new Neuron(id, spec.activation(), bias));
            }
            network.addLayer(layer);
        }
        return network;
    }
}
