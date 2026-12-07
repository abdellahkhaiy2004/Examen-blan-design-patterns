package ma.enset.neuralnetwork.security;

public enum Role {
    /** Peut utiliser un réseau entraîné (predict). */
    USER,
    /** Peut construire et entraîner des réseaux. */
    DATA_SCIENTIST,
    /** Accès complet. */
    ADMIN
}
