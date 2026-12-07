package ma.enset.neuralnetwork.activation;

/** f(x) = 1 / (1 + e^-x) */
public class Sigmoid implements ActivationFunction {

    @Override
    public double apply(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    @Override
    public double derivative(double x) {
        double s = apply(x);
        return s * (1 - s);
    }

    @Override
    public String name() {
        return "Sigmoid";
    }
}
