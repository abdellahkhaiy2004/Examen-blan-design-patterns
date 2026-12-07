package ma.enset.neuralnetwork.activation;

/**
 * Strategy : famille de fonctions d'activation encapsulées et interchangeables
 * au niveau des neurones qui les utilisent.
 */
public interface ActivationFunction {

    /** Valeur de la fonction pour une somme pondérée S. */
    double apply(double x);

    /** Dérivée utilisée par la rétropropagation (approximation numérique par défaut). */
    default double derivative(double x) {
        double h = 1e-6;
        return (apply(x + h) - apply(x - h)) / (2 * h);
    }

    /**
     * Application sur le vecteur des sommes d'une couche. Les fonctions élément par élément
     * gardent ce comportement ; SoftMax le redéfinit car elle dépend de toute la couche.
     */
    default double[] apply(double[] sums) {
        double[] out = new double[sums.length];
        for (int i = 0; i < sums.length; i++) {
            out[i] = apply(sums[i]);
        }
        return out;
    }

    /** Vrai si la fonction doit être appliquée sur toute la couche à la fois (ex. SoftMax). */
    default boolean isVectorial() {
        return false;
    }

    String name();
}
