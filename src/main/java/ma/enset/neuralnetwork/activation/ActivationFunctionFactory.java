package ma.enset.neuralnetwork.activation;

import ma.enset.neuralnetwork.activation.legacy.LegacyActivationAdapter;
import ma.enset.neuralnetwork.activation.legacy.LegacyTanhFunction;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;

/**
 * Factory : crée une fonction d'activation à partir de son nom.
 * Les fonctions étant sans état, une seule instance par type est partagée.
 */
public final class ActivationFunctionFactory {

    private static final Map<String, Supplier<ActivationFunction>> REGISTRY = new ConcurrentHashMap<>();
    private static final Map<String, ActivationFunction> CACHE = new ConcurrentHashMap<>();

    static {
        register("sigmoid", Sigmoid::new);
        register("identity", Identity::new);
        register("relu", ReLU::new);
        register("tanh", Tanh::new);
        register("softmax", SoftMax::new);
        register("legacy-tanh", () -> new LegacyActivationAdapter(new LegacyTanhFunction()));
    }

    private ActivationFunctionFactory() {
    }

    /** Permet d'ajouter une nouvelle fonction sans modifier la fabrique (principe ouvert/fermé). */
    public static void register(String name, Supplier<ActivationFunction> supplier) {
        REGISTRY.put(name.toLowerCase(), supplier);
        CACHE.remove(name.toLowerCase());
    }

    public static ActivationFunction create(String name) {
        String key = name.toLowerCase();
        Supplier<ActivationFunction> supplier = REGISTRY.get(key);
        if (supplier == null) {
            throw new IllegalArgumentException("Fonction d'activation inconnue : " + name);
        }
        return CACHE.computeIfAbsent(key, k -> supplier.get());
    }
}
