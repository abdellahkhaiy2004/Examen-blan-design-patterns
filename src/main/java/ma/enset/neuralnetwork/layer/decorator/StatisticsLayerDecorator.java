package ma.enset.neuralnetwork.layer.decorator;

import ma.enset.neuralnetwork.layer.Layer;

/** Collecte des statistiques (min, max, moyenne) sur les sorties de la couche. */
public class StatisticsLayerDecorator extends LayerDecorator {

    private long count;
    private double total;
    private double min = Double.POSITIVE_INFINITY;
    private double max = Double.NEGATIVE_INFINITY;

    public StatisticsLayerDecorator(Layer wrapped) {
        super(wrapped);
    }

    @Override
    public double[] forward(double[] input) {
        double[] out = super.forward(input);
        for (double v : out) {
            count++;
            total += v;
            min = Math.min(min, v);
            max = Math.max(max, v);
        }
        return out;
    }

    @Override
    protected String feature() {
        return "Statistics";
    }

    public double getMean() {
        return count == 0 ? 0 : total / count;
    }

    public double getMin() {
        return min;
    }

    public double getMax() {
        return max;
    }

    public long getCount() {
        return count;
    }
}
