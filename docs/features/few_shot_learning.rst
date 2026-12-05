=================
Few-Shot Learning
=================

Few-shot learning trains a model to tell classes apart from only a few labelled examples of each, instead of
learning a fixed set of classes from a large dataset. It is new in 1.7.0 and used by
:doc:`/examples/wifi_csi_proximity_detection`.

Why Few-Shot
------------

Some signals depend heavily on the deployment. Wi-Fi CSI changes with the room, the router position and the
furniture, so a classifier trained in one setup often degrades in another, and collecting a large labelled
dataset for every installation is impractical. A few-shot model learns a general notion of "similar" and
"different", and the classes are defined on site from a few examples.

Prototypical Networks
---------------------

1. An **encoder** maps each input window to an embedding vector.
2. The **prototype** of a class is the mean embedding of its few labelled examples (the *support set*).
3. A new window (a *query*) is assigned to the class whose prototype is nearest in embedding space (Euclidean
   distance).

**Training is episodic.** Each step (an *episode*) samples ``k_shot`` support windows and ``batch_size`` query
windows per class from the source domain, builds the prototypes from the support windows, and updates the encoder
so query windows land closest to their own prototype.

**At deployment**, the application collects ``k_shot`` windows per class in the new environment, builds the
prototypes, and classifies live windows by nearest prototype. No retraining is needed.

**Evaluation is cross-domain.** The model trains and validates on a *source domain* and is tested on a different
*target domain*. At test time ``k_shot`` support windows per class are drawn from the target data, ``test_draws``
times, and the accuracy over the remaining windows is reported.

Configuration
-------------

Few-shot tasks use the task category ``timeseries_classification_few_shot``, which selects the prototypical
trainer. The extra ``dataset`` keys are ignored by other task categories:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Key
     - Default
     - Meaning
   * - ``dataset.k_shot``
     - 10
     - Support examples per class per episode, and the headline k at test time
   * - ``dataset.n_episodes``
     - derived
     - Episodes per epoch. When unset it is derived from the dataset size.
   * - ``dataset.test_draws``
     - 300
     - Random support draws per k at test time

Rules and Limitations
---------------------

* The dataset must include ``annotations/instances_{train,val,test}_list.txt``. They are never auto-generated.
* ``training.auto_quantization`` must stay ``False``. The model outputs embeddings, not class logits.
* Quantization-aware training (``quantization: 2``) is used by the shipped config.
* Currently one application uses this category: ``wifi_csi_proximity_detection`` on CC35X1.

See Also
--------

* :doc:`/examples/wifi_csi_proximity_detection`
* :doc:`/application_types/timeseries_classification`
