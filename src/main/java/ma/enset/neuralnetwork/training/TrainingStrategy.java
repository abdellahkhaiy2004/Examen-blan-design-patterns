package ma.enset.neuralnetwork.training;

import ma.enset.neuralnetwork.layer.Layer;

import java.util.List;
import java.util.function.Function;

/** Strategy : algorithme d'apprentissage interchangeable. */
public interface TrainingStrategy {

    TrainingReport train(List<Layer> layers, Function<double[], double[]> forward,
                         double[][] inputs, double[][] targets, int epochs, EpochListener listener);

    String name();
}
