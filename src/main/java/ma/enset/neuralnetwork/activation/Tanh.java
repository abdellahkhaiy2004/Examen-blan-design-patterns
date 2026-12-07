package ma.enset.neuralnetwork.activation;

/** f(x) = tanh(x) */
public class Tanh implements ActivationFunction {

    @Override
    public double apply(double x) {
        return Math.tanh(x);
    }

    @Override
    public double derivative(double x) {
        double t = Math.tanh(x);
        return 1 - t * t;
    }

    @Override
    public String name() {
        return "Tanh";
    }
}
