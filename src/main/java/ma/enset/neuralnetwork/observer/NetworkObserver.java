package ma.enset.neuralnetwork.observer;

/** Observer : composant notifié à chaque changement d'état du réseau. */
@FunctionalInterface
public interface NetworkObserver {

    void update(NetworkEvent event);
}
