package ma.enset.neuralnetwork.aspects;

import ma.enset.neuralnetwork.security.SensitiveData;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.DeclarePrecedence;
import org.aspectj.lang.annotation.Pointcut;
import org.aspectj.lang.reflect.MethodSignature;

import java.io.IOException;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.util.Arrays;
import java.util.logging.ConsoleHandler;
import java.util.logging.FileHandler;
import java.util.logging.Formatter;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

/**
 * Aspect de journalisation de toutes les méthodes de l'application : entrée (arguments),
 * sortie (résultat, durée) et exceptions.
 * Niveaux : INFO pour les méthodes publiques de NeuralNetwork, FINE pour toutes les autres.
 * L'aspect de journalisation est appliqué avant l'aspect de sécurité, pour tracer aussi les accès refusés.
 */
@Aspect
@DeclarePrecedence("LoggingAspect, SecurityAspect")
public class LoggingAspect {

    private static final Logger LOG = Logger.getLogger("ma.enset.neuralnetwork");
    private static final ThreadLocal<Integer> DEPTH = ThreadLocal.withInitial(() -> 0);
    private static final Formatter FORMATTER = new Formatter() {
        private final DateTimeFormatter time = DateTimeFormatter.ofPattern("HH:mm:ss.SSS");

        @Override
        public String format(LogRecord r) {
            return "[" + LocalTime.now().format(time) + "] " + String.format("%-6s", r.getLevel()) + " " + r.getMessage() + "\n";
        }
    };
    private static final ConsoleHandler CONSOLE = new ConsoleHandler();

    static {
        LOG.setUseParentHandlers(false);
        LOG.setLevel(Level.ALL);
        CONSOLE.setFormatter(FORMATTER);
        CONSOLE.setLevel(Level.WARNING);
        LOG.addHandler(CONSOLE);
    }

    /** Niveau minimal affiché dans la console (WARNING par défaut). */
    public static void setConsoleLevel(Level level) {
        CONSOLE.setLevel(level);
    }

    /** Écrit le journal complet (niveau donné) dans un fichier. */
    public static void enableFileLogging(String path, Level level) throws IOException {
        Handler file = new FileHandler(path, false);
        file.setFormatter(FORMATTER);
        file.setLevel(level);
        file.setEncoding("UTF-8");
        LOG.addHandler(file);
    }

    @Pointcut("execution(* ma.enset.neuralnetwork..*(..))"
            + " && !within(ma.enset.neuralnetwork.aspects..*)"
            + " && !within(*..*Test)"
            + " && !execution(* ma.enset.neuralnetwork..get*())"
            + " && !execution(* ma.enset.neuralnetwork..is*())"
            + " && !execution(* ma.enset.neuralnetwork..size())"
            + " && !execution(void ma.enset.neuralnetwork..set*(..))")
    public void applicationMethods() {
    }

    /** Méthodes appelées à l'intérieur d'un entraînement (des millions d'appels). */
    @Pointcut("cflowbelow(execution(* ma.enset.neuralnetwork.training.TrainingStrategy+.train(..)))")
    public void duringTraining() {
    }

    /**
     * Toutes les méthodes sont journalisées, sauf les calculs internes d'un entraînement :
     * la méthode train() elle-même est tracée avec sa durée et son résultat, ce qui évite
     * de ralentir l'apprentissage et de produire des millions de lignes.
     */
    @Around("applicationMethods() && !duringTraining()")
    public Object logMethod(ProceedingJoinPoint pjp) throws Throwable {
        Class<?> type = pjp.getSignature().getDeclaringType();
        boolean networkApi = type.getSimpleName().equals("NeuralNetwork")
                && java.lang.reflect.Modifier.isPublic(pjp.getSignature().getModifiers());
        return log(pjp, networkApi ? Level.INFO : Level.FINE);
    }

    private Object log(ProceedingJoinPoint pjp, Level level) throws Throwable {
        if (!LOG.isLoggable(level)) {
            return pjp.proceed();
        }
        int depth = DEPTH.get();
        String indent = "  ".repeat(depth);
        String method = pjp.getSignature().getDeclaringType().getSimpleName() + "." + pjp.getSignature().getName();
        LOG.log(level, indent + "--> " + method + "(" + arguments(pjp) + ")");
        long start = System.nanoTime();
        DEPTH.set(depth + 1);
        try {
            Object result = pjp.proceed();
            long micros = (System.nanoTime() - start) / 1000;
            String shown = isVoid(pjp) ? "" : " = " + (isSensitive(pjp) ? "***" : format(result));
            LOG.log(level, indent + "<-- " + method + shown + " [" + micros + " µs]");
            return result;
        } catch (Throwable t) {
            LOG.log(level == Level.INFO ? Level.WARNING : level,
                    indent + "<!> " + method + " a levé " + t.getClass().getSimpleName() + " : " + t.getMessage());
            throw t;
        } finally {
            DEPTH.set(depth);
        }
    }

    private static boolean isVoid(ProceedingJoinPoint pjp) {
        return pjp.getSignature() instanceof MethodSignature ms && ms.getReturnType() == void.class;
    }

    private static boolean isSensitive(ProceedingJoinPoint pjp) {
        return pjp.getSignature() instanceof MethodSignature ms
                && ms.getMethod().isAnnotationPresent(SensitiveData.class);
    }

    private static String arguments(ProceedingJoinPoint pjp) {
        if (isSensitive(pjp)) {
            return "***";
        }
        StringBuilder sb = new StringBuilder();
        for (Object arg : pjp.getArgs()) {
            if (!sb.isEmpty()) {
                sb.append(", ");
            }
            sb.append(format(arg));
        }
        return sb.toString();
    }

    private static String format(Object value) {
        if (value instanceof double[] a) {
            return Arrays.toString(Arrays.stream(a).map(v -> Math.round(v * 1000) / 1000.0).toArray());
        }
        if (value instanceof double[][] m) {
            return "double[" + m.length + "][]";
        }
        if (value instanceof Object[] objects) {
            return Arrays.toString(objects);
        }
        String s = String.valueOf(value);
        return s.length() > 80 ? s.substring(0, 77) + "..." : s;
    }
}
