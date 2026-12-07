package ma.enset.neuralnetwork.activation;

/**
 * SoftMax : transforme les sommes d'une couche en probabilités dont la somme vaut 1.
 * Elle dépend de toutes les sommes de la couche, d'où isVectorial() = true.
 */
public class SoftMax implements ActivationFunction {

    /** Appliquée seule, sur un neurone isolé, SoftMax vaut toujours 1. */
    @Override
    public double apply(double x) {
        return 1.0;
    }

    @Override
    public double[] apply(double[] sums) {
        double max = Double.NEGATIVE_INFINITY;
        for (double s : sums) {
            max = Math.max(max, s);
        }
        double total = 0;
        double[] out = new double[sums.length];
        for (int i = 0; i < sums.length; i++) {
            out[i] = Math.exp(sums[i] - max); // stabilité numérique
            total += out[i];
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= total;
        }
        return out;
    }

    @Override
    public boolean isVectorial() {
        return true;
    }

    @Override
    public String name() {
        return "SoftMax";
    }
}
