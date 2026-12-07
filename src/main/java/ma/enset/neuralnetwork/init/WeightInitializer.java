package ma.enset.neuralnetwork.init;

/** Strategy : manière d'initialiser les poids (dans [0, 1]) et les biais. */
public interface WeightInitializer {

    double nextWeight();

    double nextBias();
}
