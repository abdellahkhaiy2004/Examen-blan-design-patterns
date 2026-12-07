package ma.enset.neuralnetwork.aspects;

import ma.enset.neuralnetwork.security.Secured;
import ma.enset.neuralnetwork.security.SecurityContext;
import org.aspectj.lang.JoinPoint;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Before;

/**
 * Aspect de sécurité : avant chaque méthode annotée @Secured, vérifie que l'utilisateur
 * connecté possède l'un des rôles requis. Le code métier ne contient aucun contrôle d'accès.
 */
@Aspect
public class SecurityAspect {

    @Before("execution(* ma.enset.neuralnetwork..*(..)) && @annotation(secured)")
    public void checkAccess(JoinPoint joinPoint, Secured secured) {
        SecurityContext.getInstance().checkAccess(secured.value(), joinPoint.getSignature().toShortString());
    }
}
