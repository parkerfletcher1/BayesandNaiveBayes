import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;

public class Bayes {

    // maps to store class probabilities and feature counts

    private Map<String, Double> classMap;
    private Map<String, Map<String, Integer>> featureMap;
    private Map<String, Integer> featureCountMap;
    private Map<String, Integer> classFeatureTotals;

    // constructor to initialize the maps

    public Bayes() {
        classMap = new HashMap<>();
        featureMap = new HashMap<>();
        featureCountMap = new HashMap<>();
        classFeatureTotals = new HashMap<>();
    }

    // method for reading the training data and populating the class and feature
    // maps

    public void train(String filePath) throws IOException {
        BufferedReader br = new BufferedReader(new FileReader(filePath));
        String line;
        while ((line = br.readLine()) != null) {
            String[] tokens = line.split(",");
            String className = tokens[3];
            classMap.put(className, classMap.getOrDefault(className, 0.0) + 1);

            featureMap.putIfAbsent(className, new HashMap<>());
            featureCountMap = featureMap.get(className);

            for (int i = 0; i < 3; i++) {
                String featureValue = tokens[i];
                String key = i + ":" + featureValue; // create a unique key for each feature
                featureCountMap.put(key, featureCountMap.getOrDefault(key, 0) + 1);
                classFeatureTotals.put(className, classFeatureTotals.getOrDefault(className, 0) + 1);
            }
        }
    }

    // method to calculate the probability of a class given the features

    public String predict(String[] inputFeatures) {
        int vocabSize = getVocabSize(featureMap);
        double maxProb = Double.NEGATIVE_INFINITY;
        String predictedClass = null;

        // Use classMap to get total records
        double trainingRecords = 0;
        for (double count : classMap.values()) {
            trainingRecords += count;
        }

        for (String className : classMap.keySet()) {
            // Prior: P(C)
            double logProb = Math.log(classMap.get(className) / trainingRecords);

            // Likelihood: P(F|C)
            Map<String, Integer> classFeatureMap = featureMap.get(className);
            double totalFeatureCountInClass = classFeatureTotals.get(className);

            for (int i = 0; i < inputFeatures.length; i++) {
                String key = i + ":" + inputFeatures[i];
                int featureCountInClass = classFeatureMap.getOrDefault(key, 0);

                // Laplace smoothing: (count + 1) / (total_features_in_class + vocabulary_size)
                logProb += Math.log((featureCountInClass + 1.0) / (totalFeatureCountInClass + vocabSize));
            }

            // Compare to find the best class
            if (logProb > maxProb) {
                maxProb = logProb;
                predictedClass = className;
            }
        }
        return predictedClass;
    }

    private int getVocabSize(Map<String, Map<String, Integer>> featureMap) {
        Set<String> vocab = new HashSet<>();
        for (Map<String, Integer> featureCounts : featureMap.values()) {
            vocab.addAll(featureCounts.keySet());
        }
        return vocab.size();
    }

    public static void main(String[] args) {
        Bayes bayes = new Bayes();
        if(args.length<2){
            System.out.println("Please provide the path to the training data and test data as arguments.");
            return;
        }
        String filePath = args[0]; // path to your training data
        String testDataPath = args[1]; // path to your test data
        try {
            BufferedReader br = new BufferedReader(new FileReader(filePath));
            bayes.train(filePath);
            bayes.loadPredictions(testDataPath);
            String[] inputFeatures = {"high", "yes", "frequent"}; // example input features
            String predictedClass = bayes.predict(inputFeatures);
            System.out.println("Predicted class: " + predictedClass);
        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    private void loadPredictions(String testDataPath) {
        try (BufferedReader br = new BufferedReader(new FileReader(testDataPath))) {
            String line;
            while ((line = br.readLine()) != null) {
                String[] tokens = line.split(",");
                String[] inputFeatures = new String[3];
                System.arraycopy(tokens, 0, inputFeatures, 0, 3);
                String predictedClass = predict(inputFeatures);
                System.out.println("Input: " + String.join(", ", inputFeatures) + " => Predicted class: " + predictedClass);
            }
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}