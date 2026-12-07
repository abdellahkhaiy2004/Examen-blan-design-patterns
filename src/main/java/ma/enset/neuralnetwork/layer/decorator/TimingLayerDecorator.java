package ma.enset.neuralnetwork.layer.decorator;

import ma.enset.neuralnetwork.layer.Layer;

/** Mesure le nombre d'appels et le temps passé dans la propagation de la couche. */
public class TimingLayerDecorator extends LayerDecorator {

    private long calls;
    private long totalNanos;

    public TimingLayerDecorator(Layer wrapped) {
        super(wrapped);
    }

    @Override
    public double[] forward(double[] input) {
        long start = System.nanoTime();
        try {
            return super.forward(input);
        } finally {
            totalNanos += System.nanoTime() - start;
            calls++;
        }
    }

    @Override
    protected String feature() {
        return "Timing";
    }

    public long getCalls() {
        return calls;
    }

    public double getAverageMicros() {
        return calls == 0 ? 0 : totalNanos / 1000.0 / calls;
    }
}
