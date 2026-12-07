package ma.enset.neuralnetwork.activation.legacy;

/**
 * Adaptee : interface d'une ancienne bibliothèque, incompatible avec ActivationFunction
 * (travail en float et noms de méthodes différents).
 */
public interface LegacyActivationFunction {

    float evaluate(float value);

    float slope(float value);

    String getLabel();
}
