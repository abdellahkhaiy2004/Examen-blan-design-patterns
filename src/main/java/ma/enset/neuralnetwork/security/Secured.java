package ma.enset.neuralnetwork.security;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/** Méthode protégée : l'utilisateur connecté doit avoir l'un des rôles indiqués (ADMIN a tous les droits). */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.METHOD)
public @interface Secured {

    Role[] value();
}
