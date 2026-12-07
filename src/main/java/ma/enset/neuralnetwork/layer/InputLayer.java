package ma.enset.neuralnetwork.layer;

import ma.enset.neuralnetwork.core.Neuron;

/** Couche d'entrée : recopie le vecteur d'entrée dans la sortie de ses neurones. */
public class InputLayer extends AbstractLayer {

    public InputLayer(String name) {
        super(name, LayerType.INPUT);
    }

    @Override
    protected void validate(double[] input) {
        super.validate(input);
        if (input.length != neurons.size()) {
            throw new IllegalArgumentException("La couche d'entrée attend " + neurons.size()
                    + " valeurs, reçu " + input.length);
        }
    }

    @Override
    protected void compute(double[] input) {
        for (int i = 0; i < input.length; i++) {
            Neuron n = neurons.get(i);
            n.setInput(input[i]);
        }
    }
}
