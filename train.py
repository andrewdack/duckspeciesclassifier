from classifier import DuckClassifier

SPECIES = ["Mallard", "Wood Duck", "Mandarin Duck"]

classifier = DuckClassifier(
    species=SPECIES,
    checkpoint_path=None
)

classifier.train(
    data_directory="data",
    epochs=10,
    learning_rate=0.001,
    save_path="models/duck_classifier.pth"
)