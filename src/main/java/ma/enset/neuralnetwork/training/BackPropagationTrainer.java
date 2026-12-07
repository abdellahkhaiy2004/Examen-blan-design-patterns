package ma.enset.neuralnetwork.training;

import ma.enset.neuralnetwork.activation.ActivationFunction;
import ma.enset.neuralnetwork.core.Connection;
import ma.enset.neuralnetwork.core.Neuron;
import ma.enset.neuralnetwork.layer.Layer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.function.Function;

/**
 * Descente de gradient stochastique avec rétropropagation de l'erreur.
 * Les échantillons sont mélangés à chaque époque pour éviter les cycles d'apprentissage.
 */
public class BackPropagationTrainer implements TrainingStrategy {

    private final double learningRate;
    private final Random random;

    public BackPropagationTrainer(double learningRate) {
        this(learningRate, 42);
    }

    public BackPropagationTrainer(double learningRate, long seed) {
        if (learningRate <= 0) {
            throw new IllegalArgumentException("Le taux d'apprentissage doit être positif");
        }
        this.learningRate = learningRate;
        this.random = new Random(seed);
    }

    @Override
    public TrainingReport train(List<Layer> layers, Function<double[], double[]> forward,
                                double[][] inputs, double[][] targets, int epochs, EpochListener listener) {
        long start = System.currentTimeMillis();
        double loss = Double.NaN;
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < inputs.length; i++) {
            order.add(i);
        }
        for (int epoch = 1; epoch <= epochs; epoch++) {
            double total = 0;
            Collections.shuffle(order, random);
            for (int s : order) {
                double[] output = forward.apply(inputs[s]);
                total += computeOutputDeltas(layers.get(layers.size() - 1), output, targets[s]);
                computeHiddenDeltas(layers);
                updateWeights(layers);
            }
            loss = total / inputs.length;
            if (listener != null) {
                listener.onEpoch(epoch, loss);
            }
        }
        return new TrainingReport(epochs, loss, System.currentTimeMillis() - start);
    }

    private double computeOutputDeltas(Layer outputLayer, double[] output, double[] target) {
        double squaredError = 0;
        List<Neuron> neurons = outputLayer.getNeurons();
        for (int j = 0; j < neurons.size(); j++) {
            Neuron n = neurons.get(j);
            double error = output[j] - target[j];
            squaredError += error * error;
            ActivationFunction f = n.getActivationFunction();
            // Avec SoftMax (et l'entropie croisée), le gradient se simplifie en (sortie - cible)
            n.setDelta(f.isVectorial() ? error : error * f.derivative(n.getSum()));
        }
        return squaredError / neurons.size();
    }

    private void computeHiddenDeltas(List<Layer> layers) {
        for (int l = layers.size() - 2; l >= 1; l--) {
            for (Neuron n : layers.get(l).getNeurons()) {
                double sum = 0;
                for (Connection c : n.getOutgoing()) {
                    sum += c.getWeight() * c.getDestination().getDelta();
                }
                n.setDelta(sum * n.getActivationFunction().derivative(n.getSum()));
            }
        }
    }

    private void updateWeights(List<Layer> layers) {
        for (int l = 1; l < layers.size(); l++) {
            for (Neuron n : layers.get(l).getNeurons()) {
                for (Connection c : n.getIncoming()) {
                    c.setWeight(c.getWeight() - learningRate * n.getDelta() * c.getSource().getOutput());
                }
                n.setBias(n.getBias() - learningRate * n.getDelta());
            }
        }
    }

    @Override
    public String name() {
        return "BackPropagation(lr=" + learningRate + ")";
    }
}
