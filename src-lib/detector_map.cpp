#include "darknet_internal.hpp"


namespace
{
	static auto & cfg_and_state = Darknet::CfgAndState::get();

	/* ********************* */
	/* PROBABILITY STRUCTURE */
	/* ********************* */
	/** BoxProbability is used to match probabilities to ground truth.  This happens in the "analysis" thread (stage 3).
	 *
	 * One instance is created for every (prediction, class) pair whose probability is greater than zero, so a single
	 * detection box may produce several of these (one per class).
	 */
	struct BoxProbability
	{
		Darknet::Box bb				= {0.0f, 0.0f, 0.0f, 0.0f}; ///< bounding box
		float probability			= 0.0f;						///< probability (score)
		int class_id				= -1;
		bool matched_ground_truth	= false;					///< @p TRUE if matched to some ground truth (greedy best-IoU of same class), else @p FALSE
		int unique_truth_index		= -1;						///< global index of matched ground truth, to prevent double counting
	};

	/* ******************* */
	/* WORK UNIT STRUCTURE */
	/* ******************* */
	/** A single unit of work ("image") which travels through all 3 pipeline stages: loading thread, prediction thread,
	 * and analysis thread.  Each stage fills in its own fields and then hands the unit to the next stage.
	 */
	struct WorkUnit
	{
		// [stage 1: loading] image resized to the network dimensions; freed by stage 2 once copied into the batch input
		Darknet::Image img = {0};

		// [stage 2: prediction] results of calling Darknet's predict(); freed by stage 3
		Darknet::Detection * predictions = nullptr;
		int number_of_predictions = 0;

		// [stage 3: analysis] results read from .txt annotation file; allocated and freed by stage 3
		box_label * ground_truth_labels = nullptr;
		int number_of_ground_truth_labels = 0;
	};

	/** Information which needs to be shared between threads.  Group it together in a structure and only share 1 struct
	 * instead of many individual fields passed around between threads.
	 */
	struct SharedInfo
	{
		Darknet::Network net;

		/// A copy of the last YOLO layer in the network.
		Darknet::Layer output_layer;

		float iou_threshold			= 0.5f;		///< user-selected IoU threshold; e.g., see command-line parm "-iou_thresh 0.5"
		float thresh_calc_avg_iou	= 0.25f; 	///< @todo what is this?  e.g., see command-line parm "-thresh 0.25"
		float detection_threshold	= 0.005f;	///< detection threshold
		float nms					= 0.45f;
		float avg_iou				= 0.0f;
		int tp_for_thresh			= 0;		///< diagnostic TP at thresh_calc_avg_iou (across all classes)
		int fp_for_thresh			= 0;		///< diagnostic FP at thresh_calc_avg_iou (across all classes)
		int unique_truth_count		= 0;		///< @todo what is this?

		std::vector<float> avg_iou_per_class;
		std::vector<int> tp_for_thresh_per_class;
		std::vector<int> fp_for_thresh_per_class;

		/** All of the predictions across the entire dataset.  Obviously, this can grow to be quite big.  But this happens in
		 * the analysis thread, which is not the bottleneck, so we can ignore trying to apply performance optimizations.
		 */
		std::vector<BoxProbability> box_probabilities;

		/** When the loading threads are faster than the prediction thread, we need to insert some pauses in between image
		 * loading.  These pauses will increase or decrease in length to accomodate for faster computers, faster drives,
		 * image sizes, resizing needs, etc.  Range will be from 5 to 150 milliseconds.
		 * @see @ref max_sleep_time_in_milliseconds
		 */
		std::atomic<int> length_of_loading_pause_in_milliseconds = 5;

		/** When the prediction thread is faster than the loading thread, we need to decrease the pause length for loading
		 * and increase the pause length between predictions.  Range will be from 5 to 150 milliseconds.
		 * @see @ref max_sleep_time_in_milliseconds
		 */
		std::atomic<int> length_of_prediction_pause_in_milliseconds = 5;

		/// The maximum amount of time a thread will sleep when it is starved or needs to pause.
		const int max_sleep_time_in_milliseconds = 150;

		/// The total number of classes in this neural network.
		size_t number_of_classes = 0;

		/** This value is important since the validation images are split into multiple input queues.  This value is the
		 * @em total of all input images, which the threads use to determine when they've finished processing all images.
		 */
		size_t total_number_of_validation_images = 0;

		/// Note the maximum work queue size, where all loading threads fill up a single work queue.  @see @ref max_work_queue_size
		const size_t number_of_loading_threads_to_start = std::clamp(std::thread::hardware_concurrency() / 2, 2U, 6U);

		/** This is the total number of images loaded into the work queue waiting to be processed.  The larger the number,
		 * the more RAM is needed (mostly to store the images).  @see @ref number_of_loading_threads_to_start
		 */
		const size_t max_work_queue_size = number_of_loading_threads_to_start * 50;

		/** This is in a vector because we often want to start multiple loading threads, and each thread requires a unique
		 * set of validation image filenames.  @see @ref number_of_loading_threads_to_start
		 */
		std::vector<Darknet::SStr> validation_image_filenames;

		/** Remember exactly how many ground truths we have for each class.  The key is the class ID, the value is the
		 * counter for that specific class.
		 */
		std::map<int, size_t> ground_truth_counts;

		/// Similar to @ref ground_truth_counts but for predictions.
		std::map<int, size_t> prediction_counts;

		/// Work is placed here once it has *finished* being loaded and prior to predictions.  @see @ref work_ready_for_predictions_mutex
		std::map<std::string, WorkUnit> work_ready_for_predictions;

		/// Work is placed here once it has *finished* predictions and is ready for calculations.  @see @ref work_ready_for_calculations_mutex
		std::map<std::string, WorkUnit> work_ready_for_calculations;

		/// Must lock prior to modifying the STL container @ref work_ready_for_predictions.
		std::mutex work_ready_for_predictions_mutex;

		/// Signalled by the loading threads when new work is queued, so the prediction thread wakes immediately instead of polling.
		std::condition_variable work_ready_for_predictions_cv;

		/// Signalled by the prediction thread when it has taken the queued work, so loading threads wake immediately instead of polling.
		std::condition_variable room_in_prediction_queue_cv;

		/// Signalled by the prediction thread when new work is queued for the calculations thread.
		std::condition_variable work_ready_for_calculations_cv;

		/// Must lock prior to modifying the STL container @ref work_ready_for_calculations.
		std::mutex work_ready_for_calculations_mutex;

		/// Set by the control thread to indicate if processing is done, or if threads need to exit early.
		std::atomic<bool> done = false;

		/// The total number of images which have been loaded from disk.
		std::atomic<size_t> count_load_performed	= 0;

		/// The number of work units that remain on the internal work queue waiting for Darknet predict().
		std::atomic<size_t> count_predict_internal	= 0;

		/// The total number of images which have been processed by Darknet predict().
		std::atomic<size_t> count_predict_performed	= 0;

		/// The number of work units that remain on the internal work queue waiting for analysis.
		std::atomic<size_t> count_analyze_internal	= 0;

		/// The total number of images which have completed the analysis.
		std::atomic<size_t> count_analyze_performed	= 0;

		/// The number of times image loading had to be paused because prediction queue had reached the maximum work units.  @see @ref max_work_queue_size
		std::atomic<size_t> count_loading_paused	= 0;

		/// The number of times predictions had to be paused because no images had been loaded and put in the work queue.
		std::atomic<size_t> count_predict_starved	= 0;

		/// The number of times analysis had to be paused because predictions hadn't yet processed images.
		std::atomic<size_t> count_analyze_starved	= 0;
	};


	/* ************************ */
	/* LOAD LOAD LOAD LOAD LOAD */
	/* ************************ */

	/** STAGE 1 of 3: Load images.  Try and do the least amount of work possible here since the loading threads are
	 * important to keeping the prediction thread fed.  @note This is called on a secondary thread!
	 *
	 * Each loading thread owns its own list of filenames (`validation_image_filenames[loading_thread_id]`).  For every file:
	 *	-# if the prediction queue is full, back off (and adapt the pause lengths) until there is room;
	 *	-# load the image and resize it to the network dimensions;
	 *	-# lock `work_ready_for_predictions_mutex` and commit the resulting WorkUnit to `work_ready_for_predictions`.
	 *
	 * Output (hand-off to stage 2): `WorkUnit::img` is filled in; all other fields are still empty.
	 */
	void detector_map_loading_thread(const size_t loading_thread_id, SharedInfo & shared_info)
	{
		TAT(TATPARMS);

		/* THIS IS CALLED ON A SECONDARY THREAD!
		 *
		 * Multiple instances of this may exist at the same time, since we typically have 2 or more loading threads.
		 *
		 * [[[*** BEWARE! ***]]]  There may be multiple copies of the loading thread running.  Only values in WorkUnit may be
		 * modified.  Values in other places, like SharedInfo, can only be modified with mutex protection or with std::atomic.
		 */

		try
		{
			cfg_and_state.set_thread_name("detector map image loading thread #" + std::to_string(loading_thread_id));

			const int w = shared_info.net.w;
			const int h = shared_info.net.h;
			const int c = shared_info.net.c;

			for (auto iter = shared_info.validation_image_filenames[loading_thread_id].begin(); iter != shared_info.validation_image_filenames[loading_thread_id].end() and cfg_and_state.must_immediately_exit == false and shared_info.done == false; iter ++)
			{
				// Back-pressure: if the prediction thread cannot keep up, block (no polling) until the queue has drained.
				{
					std::unique_lock lock(shared_info.work_ready_for_predictions_mutex);
					while (shared_info.work_ready_for_predictions.size() >= shared_info.max_work_queue_size and cfg_and_state.must_immediately_exit == false and shared_info.done == false)
					{
						shared_info.count_loading_paused ++;
						shared_info.room_in_prediction_queue_cv.wait_for(lock, std::chrono::milliseconds(100));
					}
				}

				shared_info.count_load_performed ++;
				std::filesystem::path fn = *iter;
				if (cfg_and_state.is_trace)
				{
					*cfg_and_state.output << "-> " << shared_info.count_load_performed << ": loading " << fn.string() << std::endl;
				}

				// load the image and resize it to match the network dimensions
				WorkUnit work;
				work.img = Darknet::load_image(iter->c_str(), w, h, c);

				// COMMIT to stage 2: from this point on the prediction thread owns this work unit.  (The lock is released at the end of the loop iteration.)
				{
					std::lock_guard lock(shared_info.work_ready_for_predictions_mutex);
					shared_info.work_ready_for_predictions[*iter] = work;
				}
				shared_info.work_ready_for_predictions_cv.notify_one();
			}

			cfg_and_state.del_thread_name();
		}
		catch (const std::exception & e)
		{
			shared_info.done = true;
			darknet_fatal_error(DARKNET_LOC, "exception caught while loading images for map: %s", e.what());
		}

		return;
	}


	/* *************************************** */
	/* PREDICT PREDICT PREDICT PREDICT PREDICT */
	/* *************************************** */

	/// Get Darknet predictions for each image.  @note This is called on a secondary thread!
	void detector_map_prediction_thread(SharedInfo & shared_info)
	{
		TAT(TATPARMS);

		// THIS IS CALLED ON A SECONDARY THREAD!

		try
		{
			cfg_and_state.set_thread_name("map prediction thread");

			std::map<std::string, WorkUnit> work_to_do;
			while (shared_info.count_predict_performed < shared_info.total_number_of_validation_images and cfg_and_state.must_immediately_exit == false and shared_info.done == false)
			{
				if (work_to_do.empty())
				{
					std::unique_lock lock(shared_info.work_ready_for_predictions_mutex);
					if (shared_info.work_ready_for_predictions.empty())
					{
						shared_info.count_predict_starved ++;
						// sleep until a loading thread hands us work (or we need to exit)
						shared_info.work_ready_for_predictions_cv.wait_for(lock, std::chrono::milliseconds(50), [&]{ return shared_info.work_ready_for_predictions.empty() == false or shared_info.done or cfg_and_state.must_immediately_exit; });
						if (shared_info.work_ready_for_predictions.empty())
						{
							continue;
						}
					}

					if (cfg_and_state.is_trace)
					{
						*cfg_and_state.output << "=> swapping in " << shared_info.work_ready_for_predictions.size() << " new work units for predictions thread" << std::endl;
					}

					shared_info.work_ready_for_predictions.swap(work_to_do);
					shared_info.count_predict_internal = work_to_do.size();
					lock.unlock();
					shared_info.room_in_prediction_queue_cv.notify_all();
				}

				// the image prediction work starts here!  Images are sent through the network in batches of net.batch.
				// The batch buffers are re-created for every pass over work_to_do; `pending` remembers which work units
				// (map iterators) are in the batch, and `sizes` remembers their original size (needed for letterbox boxes).

				const size_t batch_size		= std::max(1, shared_info.net.batch);
				const size_t image_floats	= static_cast<size_t>(shared_info.net.w) * shared_info.net.h * shared_info.net.c;
				std::vector<float> batch_input(batch_size * image_floats, 0.0f);
				std::vector<std::map<std::string, WorkUnit>::iterator> pending;
				std::vector<std::pair<int, int>> sizes; // original image sizes

				for (auto it = work_to_do.begin(); it != work_to_do.end(); ++it)
				{
					if (cfg_and_state.must_immediately_exit)
					{
						break;
					}

					WorkUnit & img_work = it->second;
					std::copy(img_work.img.data, img_work.img.data + image_floats, batch_input.begin() + pending.size() * image_floats);
					sizes.emplace_back(img_work.img.w, img_work.img.h);
					Darknet::free_image(img_work.img);
					pending.push_back(it);

					if (pending.size() < batch_size and std::next(it) != work_to_do.end())
					{
						continue; // keep filling the batch
					}

					// the batch is complete (or this is the final partial batch), so run the network once for all images in it
					network_predict(shared_info.net, batch_input.data());

					// convert the raw network output into detections, one image (batch slot) at a time
					for (size_t slot = 0; slot < pending.size(); slot ++)
					{
						const std::string & fn	= pending[slot]->first;
						WorkUnit & work			= pending[slot]->second;
						const auto [image_width, image_height] = sizes[slot];
						const int batch_index	= slot;

						shared_info.count_predict_performed ++;
						if (cfg_and_state.is_trace)
						{
							*cfg_and_state.output << "-> " << shared_info.count_predict_performed << ": predicting with " << fn << std::endl;
						}

						const float hierarchy_threshold = 0.5f;
						work.predictions = make_network_boxes_batch(&shared_info.net, shared_info.detection_threshold, &work.number_of_predictions, batch_index);
						if (shared_info.net.letter_box == LETTERBOX_DATA) /// @todo we should eventually get rid of letterbox
						{
							fill_network_boxes_batch(&shared_info.net, image_width, image_height, shared_info.detection_threshold, hierarchy_threshold, 0, 1, work.predictions, shared_info.net.letter_box, batch_index);
						}
						else
						{
							fill_network_boxes_batch(&shared_info.net, 1, 1, shared_info.detection_threshold, hierarchy_threshold, 0, 0, work.predictions, shared_info.net.letter_box, batch_index);
						}

						// NMS is done by the calculations thread so the GPU is not left idle while we sort boxes.

						// COMMIT to stage 3: from this point on the calculations thread owns this work unit.
						{
							std::lock_guard lock(shared_info.work_ready_for_calculations_mutex);
							shared_info.work_ready_for_calculations[fn] = work;
						}
						shared_info.count_predict_internal --;
					}
					shared_info.work_ready_for_calculations_cv.notify_one();

					pending.clear();
					sizes.clear();
				}
				work_to_do.clear();
				shared_info.count_predict_internal = 0;
			}

			cfg_and_state.del_thread_name();
		}
		catch (const std::exception & e)
		{
			shared_info.done = true;
			darknet_fatal_error(DARKNET_LOC, "exception caught while obtaining predictions for map: %s", e.what());
		}

		return;
	}


	/* ******************************************** */
	/* ANALYSIS ANALYSIS ANALYSIS ANALYSIS ANALYSIS */
	/* ******************************************** */

	/// Run mAP calculations for each image.  Ground truth annotations are also loaded here to reduce the tasks done by the image loading thread.  @note This is called on a secondary thread!
	void detector_map_calculations_thread(SharedInfo & shared_info)
	{
		TAT(TATPARMS);

		// THIS IS CALLED ON A SECONDARY THREAD!

		try
		{
			cfg_and_state.set_thread_name("map calculations thread");

			std::map<std::string, WorkUnit> work_to_do;
			while (shared_info.count_analyze_performed < shared_info.total_number_of_validation_images and cfg_and_state.must_immediately_exit == false and shared_info.done == false)
			{
				if (work_to_do.empty())
				{
					std::unique_lock lock(shared_info.work_ready_for_calculations_mutex);
					if (shared_info.work_ready_for_calculations.empty())
					{
						shared_info.count_analyze_starved ++;
						shared_info.work_ready_for_calculations_cv.wait_for(lock, std::chrono::milliseconds(50), [&]{ return shared_info.work_ready_for_calculations.empty() == false or shared_info.done or cfg_and_state.must_immediately_exit; });
						if (shared_info.work_ready_for_calculations.empty())
						{
							continue;
						}
					}

					if (cfg_and_state.is_trace)
					{
						*cfg_and_state.output << "=> swapping in " << shared_info.work_ready_for_calculations.size() << " new work units for calculations thread" << std::endl;
					}
					shared_info.work_ready_for_calculations.swap(work_to_do);
					shared_info.count_analyze_internal = work_to_do.size();
				}

				for (auto & [fn, work] : work_to_do)
				{
					if (cfg_and_state.must_immediately_exit)
					{
						break;
					}

					// NMS was deferred from the prediction thread (it only touches this work unit's detections)
					if (shared_info.nms)
					{
						if (shared_info.output_layer.nms_kind == DEFAULT_NMS)
						{
							do_nms_sort(work.predictions, work.number_of_predictions, shared_info.output_layer.classes, shared_info.nms);
						}
						else
						{
							// normal codepath is here
							diounms_sort(work.predictions, work.number_of_predictions, shared_info.output_layer.classes, shared_info.nms, shared_info.output_layer.nms_kind, shared_info.output_layer.beta_nms);
						}
					}


					shared_info.count_analyze_performed ++;
					if (cfg_and_state.is_trace)
					{
						*cfg_and_state.output << "-> " << shared_info.count_analyze_performed << ": performing calculations with " << fn << std::endl;
					}

					// (3a) load the ground truth annotations for this image
					const auto ground_truth_fn = std::filesystem::path(fn).replace_extension(".txt");
					work.ground_truth_labels = read_boxes(ground_truth_fn.string().c_str(), &work.number_of_ground_truth_labels);
					if (cfg_and_state.is_trace)
					{
						*cfg_and_state.output << "-> " << shared_info.count_load_performed << ": loading " << ground_truth_fn.string() << " (" << work.number_of_ground_truth_labels << " ground truth labels)" << std::endl;
					}
					for (int j = 0; j < work.number_of_ground_truth_labels and cfg_and_state.must_immediately_exit == false; ++j)
					{
						const auto & ground_truth = work.ground_truth_labels[j];
						if (ground_truth.id < 0 or ground_truth.id >= shared_info.number_of_classes)
						{
							darknet_fatal_error(DARKNET_LOC, "invalid ground truth: class id #%d at line #%d in %s", ground_truth.id, j+1, ground_truth_fn.string().c_str());
						}

						// get an accurate count of ground truths for every class in the neural network
						shared_info.ground_truth_counts[ground_truth.id] ++;
					}

					const size_t checkpoint_box_probabilities = shared_info.box_probabilities.size();

					// (3b) go through all the predictions in this image, and try to match each one to a ground truth
					for (size_t idx = 0; idx < work.number_of_predictions and cfg_and_state.must_immediately_exit == false; idx ++)
					{
						const auto & prediction = work.predictions[idx];

						for (int class_id = 0; class_id < shared_info.number_of_classes and cfg_and_state.must_immediately_exit == false; class_id ++)
						{
							const float probability = prediction.prob[class_id];
							if (probability <= 0.0f)
							{
								// this prediction does not include this class
								continue;
							}

							shared_info.prediction_counts[class_id] ++;

							BoxProbability bp;
							bp.bb			= prediction.bbox;
							bp.probability	= probability;
							bp.class_id		= class_id;
							shared_info.box_probabilities.push_back(bp);

							auto & box_probability = *shared_info.box_probabilities.rbegin();

							// see which ground truth best matches this prediction

							int truth_index = -1;
							float best_iou = 0.0f;
							for (int j = 0; j < work.number_of_ground_truth_labels and cfg_and_state.must_immediately_exit == false; j++)
							{
								const auto & ground_truth = work.ground_truth_labels[j];

								if (ground_truth.id != bp.class_id)
								{
									continue;
								}

								// the classes match, so now figure out the IoU between the prediction and the ground truth

								const Darknet::Box box = {ground_truth.x, ground_truth.y, ground_truth.w, ground_truth.h};
								const float current_iou = box_iou(prediction.bbox, box);
								if (current_iou > shared_info.iou_threshold and current_iou > best_iou)
								{
									best_iou = current_iou;
									truth_index = shared_info.unique_truth_count + j;
								}
							}

							// remember the best IoU
							if (truth_index > -1)
							{
								box_probability.matched_ground_truth = true;
								box_probability.unique_truth_index = truth_index;
							}

							// calc avg IoU, true-positives, false-positives for required Threshold
							if (probability > shared_info.thresh_calc_avg_iou)
							{
								bool found = false;

								/* Mirror the old logic: only compare against detections from this image, i.e., those added since
								 * checkpoint_box_probabilities.
								 * shared_info.box_probabilities.size() is the *current* global count.  We stop at size() - 1 to avoid
								 * comparing the detection to itself.
								 */
								const size_t current_count = shared_info.box_probabilities.size();

								if (current_count > checkpoint_box_probabilities)
								{
									for (size_t z = checkpoint_box_probabilities; z < current_count - 1 and cfg_and_state.must_immediately_exit == false; ++z)
									{
										if (shared_info.box_probabilities[z].unique_truth_index == truth_index)
										{
											found = true;
											break;
										}
									}
								}

								if (truth_index > -1 and found == false)
								{
									shared_info.avg_iou += best_iou;
									shared_info.tp_for_thresh ++;
									shared_info.avg_iou_per_class[class_id] += best_iou;
									shared_info.tp_for_thresh_per_class[class_id]++;
								}
								else
								{
									shared_info.fp_for_thresh ++;
									shared_info.fp_for_thresh_per_class[class_id] ++;
								}
							}
						}
					}

					// (3c) done with this image; ground truth indexes for the next image start after this image's labels
					shared_info.unique_truth_count += work.number_of_ground_truth_labels;
					free(work.ground_truth_labels);
					work.ground_truth_labels = nullptr;
					free_detections(work.predictions, work.number_of_predictions);
					work.predictions = nullptr;

					shared_info.count_analyze_internal --;
				}

				work_to_do.clear();
				shared_info.count_analyze_internal = 0;
			}

			cfg_and_state.del_thread_name();
		}
		catch (const std::exception & e)
		{
			shared_info.done = true;
			darknet_fatal_error(DARKNET_LOC, "exception caught while calculating results for map: %s", e.what());
		}

		return;
	}
}


/* ******************** */
/* DETECTOR MAP COMMAND */
/* ******************** */

float validate_detector_map(const char * datacfg, const char * cfgfile, const char * weightfile, float thresh_calc_avg_iou, const float iou_thresh, const int map_points, int letter_box, Darknet::Network * existing_net)
{
	TAT(TATPARMS);

	/* The overall flow of this function is:
	 *
	 *		1) load (or re-use) the network and read the list of validation images
	 *		2) start the loading, prediction, and analysis threads
	 *		3) monitor progress and print stats until all stages have processed every image (or stalled / been cancelled)
	 *		4) join the threads, sort all predictions by probability, and build the precision/recall data for each class
	 *		5) calculate AP for each class, average it into mAP, and print the results
	 *
	 * This function is called in 2 situations:
	 *
	 *		1) During training every once in a while to calculate mAP%
	 *
	 *		2) Manually from the CLI when running a command such as the following:
	 *
	 *				darknet detector map LegoGears.cfg LegoGears_best.weights LegoGears.data
	 *
	 * This re-write of validate_detector_map() was introduced in v5.1.  The previous function was deleted.
	 */

	*cfg_and_state.output << "Calculating mAP (mean average precision) with threshold " << thresh_calc_avg_iou << " and IoU threshold " << iou_thresh << "." << std::endl;

	SharedInfo shared_info;

	/* ***************************************************** */
	/* STEP 1: LOAD THE NETWORK AND LIST OF VALIDATION IMAGES */
	/* ***************************************************** */

	// load the network, or re-use the network already loaded
	list * options = read_data_cfg(datacfg);
	std::string validation_filename = option_find_str(options, "valid", nullptr);
	if (existing_net) // if we're being called in the middle of training a network
	{
		const char * train_images = option_find_str(options, "train", nullptr);
		validation_filename = option_find_str(options, "valid", train_images);
		shared_info.net = *existing_net;
		free_network_recurrent_state(*existing_net);
	}
	else
	{
		shared_info.net = parse_network_cfg_custom(cfgfile, 4, 1); // set batch=4
		if (weightfile)
		{
			load_weights(&shared_info.net, weightfile);
		}
		fuse_conv_batchnorm(shared_info.net);
		calculate_binary_weights(&shared_info.net);
		Darknet::load_names(&shared_info.net, option_find_str(options, "names", "unknown.names"));
	}
	free_list_contents_kvp(options);
	free_list(options);

	shared_info.net.subdivisions = 1;

	// split the validation images into multiple sets, where each one will be given to a different thread to load from disk
	shared_info.validation_image_filenames.resize(shared_info.number_of_loading_threads_to_start);
	if (std::filesystem::exists(validation_filename))
	{
		Darknet::SStr check_for_duplicate_filenames;
		std::ifstream ifs(validation_filename);
		std::string line;
		while (std::getline(ifs, line) and cfg_and_state.must_immediately_exit == false)
		{
			std::filesystem::path path = line;
			if (std::filesystem::exists(path) == false)
			{
				darknet_fatal_error(DARKNET_LOC, "%s line #%u: validation image filename is invalid: \"%s\"", validation_filename.c_str(), shared_info.total_number_of_validation_images + 1, path.string().c_str());
			}
			path = std::filesystem::canonical(path);
			if (check_for_duplicate_filenames.count(path.string()) != 0)
			{
				darknet_fatal_error(DARKNET_LOC, "%s line #%u: duplicate validation filename: \"%s\"", validation_filename.c_str(), shared_info.total_number_of_validation_images + 1, path.string().c_str());
			}
			check_for_duplicate_filenames.insert(path.string());

			const auto txt = std::filesystem::path(path).replace_extension(".txt");
			if (std::filesystem::exists(txt) == false)
			{
				darknet_fatal_error(DARKNET_LOC, "%s line #%u: validation image does not have a corresponding .txt annotation file: \"%s\"", validation_filename.c_str(), shared_info.total_number_of_validation_images + 1, path.string().c_str());
			}

			const size_t idx = (shared_info.total_number_of_validation_images % shared_info.number_of_loading_threads_to_start);
			shared_info.validation_image_filenames[idx].insert(path.string());
			shared_info.total_number_of_validation_images ++;
		}
	}

	if (shared_info.total_number_of_validation_images == 0)
	{
		darknet_fatal_error(DARKNET_LOC, "no validation images available (verify %s)", validation_filename.c_str());
	}

	const size_t actual_batch_size = shared_info.net.batch * shared_info.net.subdivisions;
	if (shared_info.total_number_of_validation_images < actual_batch_size)
	{
		Darknet::display_warning_msg("Warning: there seems to be very few validation images (num=" + std::to_string(shared_info.total_number_of_validation_images) + ", batch=" + std::to_string(actual_batch_size) + ")\n");
	}

	shared_info.output_layer = shared_info.net.layers[shared_info.net.n - 1];
	for (int k = 0; k < shared_info.net.n and cfg_and_state.must_immediately_exit == false; ++k)
	{
		Darknet::Layer & lk = shared_info.net.layers[k];
		if (lk.type == Darknet::ELayerType::YOLO			or
			lk.type == Darknet::ELayerType::GAUSSIAN_YOLO	or
			lk.type == Darknet::ELayerType::REGION			)
		{
			shared_info.output_layer = lk;
			*cfg_and_state.output << "-> detection layer #" << k << " is type " << static_cast<int>(lk.type) << " (" << Darknet::to_string(lk.type) << ")" << std::endl;
		}
	}

	shared_info.nms					= 0.45f;
	shared_info.iou_threshold		= iou_thresh;
	shared_info.detection_threshold	= 0.005f;
	shared_info.thresh_calc_avg_iou	= thresh_calc_avg_iou;
	shared_info.number_of_classes	= shared_info.output_layer.classes;

	shared_info.avg_iou_per_class		.resize(shared_info.number_of_classes, 0.0f);
	shared_info.tp_for_thresh_per_class	.resize(shared_info.number_of_classes, 0);
	shared_info.fp_for_thresh_per_class	.resize(shared_info.number_of_classes, 0);
	for (int class_idx = 0; class_idx < shared_info.number_of_classes and cfg_and_state.must_immediately_exit == false; class_idx ++)
	{
		shared_info.ground_truth_counts		[class_idx] = 0;
		shared_info.prediction_counts		[class_idx] = 0;
	}

	*cfg_and_state.output
		<< "-> " << shared_info.total_number_of_validation_images << " validation images"
		<< " for " << shared_info.number_of_classes << " class" << (shared_info.number_of_classes == 1 ? "" : "es") << std::endl
		<< "-> " << shared_info.number_of_loading_threads_to_start << " loading thread" << (shared_info.number_of_loading_threads_to_start == 1 ? "" : "s")
		<< " with a maximum work queue size of " << shared_info.max_work_queue_size << " images" << std::endl;

	const auto timestamp_start = std::chrono::high_resolution_clock::now();

	/* ************************************************************************* */
	/* START THE THREADS THAT LOAD, PREDICT, AND RUNS THE NECESSARY CALCULATIONS */
	/* ************************************************************************* */

	Darknet::VThreads all_threads;
	for (size_t idx = 0; idx < shared_info.number_of_loading_threads_to_start and cfg_and_state.must_immediately_exit == false; idx ++)
	{
		*cfg_and_state.output << "-> starting loading thread #" << idx << " with " << shared_info.validation_image_filenames[idx].size() << " images" << std::endl;
		all_threads.emplace_back(detector_map_loading_thread, idx, std::ref(shared_info));
	}

	// give the loading threads time to load some images before we start the other threads
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	all_threads.emplace_back(detector_map_prediction_thread,	std::ref(shared_info));
	all_threads.emplace_back(detector_map_calculations_thread,	std::ref(shared_info));

	/* ******************************* */
	/* WAIT UNTIL ALL THREADS ARE DONE */
	/* ******************************* */

	/* The main thread is only a monitor.  Every 750 milliseconds it checks the 3 stage counters (load / predict / analyze),
	 * sets `done` once all 3 have reached the total number of images, detects stalls (no progress for ~12 seconds), and
	 * prints a progress line.  Setting `done` also tells any remaining worker thread to exit.
	 */

	size_t no_change_detected		= 0;
	size_t previous_count_analyze	= 0;
	auto previous_timestamp			= timestamp_start;

	while (cfg_and_state.must_immediately_exit == false and not shared_info.done)
	{
		std::this_thread::sleep_for(std::chrono::milliseconds(750));

		if (shared_info.count_load_performed	>= shared_info.total_number_of_validation_images and
			shared_info.count_predict_performed	>= shared_info.total_number_of_validation_images and
			shared_info.count_analyze_performed	>= shared_info.total_number_of_validation_images)
		{
			shared_info.done = true;
		}

		if (previous_count_analyze != shared_info.count_analyze_performed)
		{
			no_change_detected = 0;
		}
		else
		{
			no_change_detected ++;

			if (no_change_detected == 8) // @ 7.5 milliseconds, this means 6 seconds with nothing changed
			{
				Darknet::display_warning_msg("\nLoading or processing images seems to have stalled.\n");
				*cfg_and_state.output << "(Perhaps re-run with --trace to help determine the cause?)" << std::endl;
			}
			if (no_change_detected > 16) // @ 7.5 milliseconds, this means 12 seconds with nothing changed
			{
				Darknet::display_warning_msg("\nExiting loop early since loading and processing images seems to have stalled.\n");
				shared_info.done = true;
			}
		}

		if (shared_info.done)
		{
			// show the "full" stats since this will be the last time through the loop
			previous_count_analyze	= 0;
			previous_timestamp		= timestamp_start;
		}

		const auto now					= std::chrono::high_resolution_clock::now();
		const float nanoseconds			= std::chrono::duration_cast<std::chrono::nanoseconds>(now - previous_timestamp).count();
		const size_t images_per_second	= std::round((shared_info.count_analyze_performed	- previous_count_analyze)	/ nanoseconds * 1000000000.0f);
		previous_count_analyze			= shared_info.count_analyze_performed;
		previous_timestamp				= now;
		const int loading_percentage	= std::round(100.0f * shared_info.count_load_performed		/ shared_info.total_number_of_validation_images);
		const int predicting_percentage	= std::round(100.0f * shared_info.count_predict_performed	/ shared_info.total_number_of_validation_images);
		const int analyzing_percentage	= std::round(100.0f * shared_info.count_analyze_performed	/ shared_info.total_number_of_validation_images);
		const bool show_details			= (shared_info.done or cfg_and_state.is_verbose or shared_info.count_predict_starved > 10);

		std::stringstream ss;
		ss	<< "\r"
			<< "-> " << images_per_second << " images/sec: "
			<< "loading #" << Darknet::in_colour(Darknet::EColour::kBrightWhite, int(shared_info.count_load_performed))
			<< " (" << Darknet::format_percentage(loading_percentage);

		if (show_details)
		{
			ss	<< ", pause="	<< shared_info.count_loading_paused
				<< ", time="	<< shared_info.length_of_loading_pause_in_milliseconds << " ms";
		}

		ss	<< "), predicting #" << Darknet::in_colour(Darknet::EColour::kBrightWhite, int(shared_info.count_predict_performed))
			<< " (" << Darknet::format_percentage(predicting_percentage);

		if (show_details)
		{
			ss	<< ", work="	<< shared_info.work_ready_for_predictions.size() << "+" << shared_info.count_predict_internal
				<< ", starve="	<< shared_info.count_predict_starved
				<< ", time="	<< shared_info.length_of_prediction_pause_in_milliseconds << " ms";
		}

		ss	<< "), analyzing #" << Darknet::in_colour(Darknet::EColour::kBrightWhite, int(shared_info.count_analyze_performed))
			<< " (" << Darknet::format_percentage(analyzing_percentage);

		if (show_details)
		{
			ss	<< ", work="	<< shared_info.work_ready_for_calculations.size() << "+" << shared_info.count_analyze_internal
				<< ", starve="	<< shared_info.count_analyze_starved;
		}
		ss	<< ")  "; // intentional trailing whitespace in case some fields (like "work") shrink
		if (cfg_and_state.is_verbose)
		{
			ss << std::endl;
		}

		*cfg_and_state.output << ss.str() << std::flush;
	}
	*cfg_and_state.output << std::endl;

	for (auto & t : all_threads)
	{
		t.join();
	}

	/* *********************************** */
	/* THREADS ARE DONE, PRINT THE RESULTS */
	/* *********************************** */

	/* From here on everything is single-threaded.  Steps:
	 *		a) finish the diagnostic averages (avg IoU at the conf threshold)
	 *		b) sort all BoxProbability entries from high to low probability
	 *		c) walk the sorted list ("rank"), accumulating TP/FP per class to produce the precision/recall curve
	 *		d) per class, integrate the curve into AP (area-under-curve, or N-point sampling when map_points != 0)
	 *		e) mAP = average of the per-class AP values
	 */

	if ((shared_info.tp_for_thresh + shared_info.fp_for_thresh) > 0)
	{
		shared_info.avg_iou /= (shared_info.tp_for_thresh + shared_info.fp_for_thresh);
	}

	for (int class_id = 0; class_id < shared_info.number_of_classes and cfg_and_state.must_immediately_exit == false; class_id ++)
	{
		const int denom = shared_info.tp_for_thresh_per_class[class_id] + shared_info.fp_for_thresh_per_class[class_id];
		if (denom > 0)
		{
			shared_info.avg_iou_per_class[class_id] /= denom;
		}
	}

	// Sort the array from high probability to low probability.
	//
	// With a test of 7125 entries in the array:
	//
	// - qsort() with function took:	576286 nanoseconds
	// - std::sort() with lambda took:	414231 nanoseconds
	//
	std::sort(/** @todo try this again in 2026? std::execution::par_unseq,*/ shared_info.box_probabilities.begin(), shared_info.box_probabilities.end(),
			[](const BoxProbability & lhs, const BoxProbability & rhs)
			{
				return lhs.probability > rhs.probability;
			});

	struct pr_t
	{
		double prob			= 0.0;
		double precision	= 0.0;
		double recall		= 0.0;
		int tp				= 0;
		int tn				= 0;
		int fp				= 0;
		int fn				= 0;
	};

	/* for the precision-recall (PR) curve
	 *
	 * Note this is a pointer-to-a-pointer.  We don't have just 1 of these per class, but these exist for every
	 * prediction...which can be quite big depending on the dataset.
	 */
	pr_t** pr = (pr_t**)xcalloc(shared_info.number_of_classes, sizeof(pr_t*));
	for (int i = 0; i < shared_info.number_of_classes and cfg_and_state.must_immediately_exit == false; ++i)
	{
		pr[i] = (pr_t*)xcalloc(std::max(size_t(1), shared_info.box_probabilities.size()), sizeof(pr_t)); // allocate at least 1 to avoid nullptr deref
	}

	*cfg_and_state.output << "detections_count=" << shared_info.box_probabilities.size() << ", unique_truth_count=" << shared_info.unique_truth_count << std::endl;

	int *truth_flags = (int*)xcalloc(std::max(1, shared_info.unique_truth_count), sizeof(int));

	/* Accumulate PR for each rank.  Predictions are visited from highest to lowest probability.  The first prediction to
	 * claim a given ground truth is a TP; any later prediction matching an already-claimed ground truth (`truth_flags`)
	 * is a duplicate and counts as a FP, as does any prediction which matched nothing.  Each rank starts from a copy of the
	 * previous rank's cumulative counts so `pr[class][rank]` is the cumulative TP/FP/FN at that probability cut-off.
	 */
	for (int rank = 0; rank < shared_info.box_probabilities.size() and cfg_and_state.must_immediately_exit == false; ++rank)
	{
		if (rank % 100 == 0)
		{
			*cfg_and_state.output << "\rrank=" << rank << " of ranks=" << shared_info.box_probabilities.size() << std::flush;
		}

		if (rank > 0)
		{
			for (int class_id = 0; class_id < shared_info.number_of_classes and cfg_and_state.must_immediately_exit == false; ++class_id)
			{
				pr[class_id][rank].tp = pr[class_id][rank - 1].tp;
				pr[class_id][rank].fp = pr[class_id][rank - 1].fp;
				pr[class_id][rank].tn = pr[class_id][rank - 1].tn;
				pr[class_id][rank].fn = pr[class_id][rank - 1].fn;
			}
		}

		const BoxProbability & d = shared_info.box_probabilities[rank];
		pr[d.class_id][rank].prob = d.probability;

		if (d.matched_ground_truth)
		{
			if (d.unique_truth_index >= 0 and d.unique_truth_index < shared_info.unique_truth_count and truth_flags[d.unique_truth_index] == 0)
			{
				truth_flags[d.unique_truth_index] = 1;
				pr[d.class_id][rank].tp++; // true positive
			}
			else
			{
				pr[d.class_id][rank].fp++; // duplicate hit on same GT
			}
		}
		else
		{
			pr[d.class_id][rank].fp++;    // false-positive
		}

		for (int i = 0; i < shared_info.number_of_classes and cfg_and_state.must_immediately_exit == false; ++i)
		{
			const int tp = pr[i][rank].tp;
			const int fp = pr[i][rank].fp;
//			const int tn = pr[i][rank].tn;
			const int fn = shared_info.ground_truth_counts[i] - tp; // remaining GT are false negatives
			pr[i][rank].fn = fn;
			pr[i][rank].precision	= (tp + fp) > 0 ? (double)tp / (double)(tp + fp) : 0.0;
			pr[i][rank].recall		= (tp + fn) > 0 ? (double)tp / (double)(tp + fn) : 0.0;

			if (rank == (shared_info.box_probabilities.size() - 1) and shared_info.prediction_counts[i] != (tp + fp))
			{
				// check for last rank
				*cfg_and_state.output
					<< "class_id="		<< i
					<< ", detections="	<< shared_info.prediction_counts[i]
					<< ", tp+fp="		<< tp + fp
					<< ", tp="			<< tp
					<< ", fp="			<< fp
					<< std::endl;
			}
		}
	}

	free(truth_flags);

	double mean_average_precision = 0.0;

	// ---- Per-class AP + reporting (no TN/accuracy/specificity) ----
	for (int class_idx = 0; class_idx < shared_info.number_of_classes and cfg_and_state.must_immediately_exit == false; ++class_idx)
	{
		double avg_precision = 0.0;

		// MS COCO - uses 101-Recall-points on PR-chart.
		// PascalVOC2007 - uses 11-Recall-points on PR-chart.
		// PascalVOC2010-2012 - uses Area-Under-Curve on PR-chart.
		// ImageNet - uses Area-Under-Curve on PR-chart.

		// correct mAP calculation: ImageNet, PascalVOC 2010-2012
		const int gt_i = shared_info.ground_truth_counts[class_idx];

		if (shared_info.box_probabilities.empty())
		{
			// No detections at all -> AP remains 0 (unless you prefer to skip classes with gt_i==0)
		}
		else if (map_points == 0) // this is the default functionality, map_points == 0
		{
			// VOC2010 / AUC of the precision envelope
			double last_recall = pr[class_idx][shared_info.box_probabilities.size() - 1].recall;
			double last_precision = pr[class_idx][shared_info.box_probabilities.size() - 1].precision;
			for (int rank = shared_info.box_probabilities.size() - 2; rank >= 0 and cfg_and_state.must_immediately_exit == false; --rank)
			{
				double delta_recall = last_recall - pr[class_idx][rank].recall;
				last_recall = pr[class_idx][rank].recall;

				if (pr[class_idx][rank].precision > last_precision)
				{
					last_precision = pr[class_idx][rank].precision;
				}

				avg_precision += delta_recall * last_precision;
			}
			//add remaining area of PR curve when recall isn't 0 at rank-1
			double delta_recall = last_recall - 0.0;
			avg_precision += delta_recall * last_precision;
		}
		else
		{
			// Sampled AP (VOC2007 11-pt, or COCO-style 101-pt sampling at a SINGLE IoU)
			if (map_points < 2)
			{
				darknet_fatal_error(DARKNET_LOC, "map_points must be >= 2 (e.g., 11 or 101).");
			}

			for (int point = 0; point < map_points and cfg_and_state.must_immediately_exit == false; ++point)
			{
				double cur_recall = (map_points == 1) ? 0.0 : (point * 1.0 / (map_points - 1));
				double cur_precision = 0.0;
				for (int rank = 0; rank < shared_info.box_probabilities.size() and cfg_and_state.must_immediately_exit == false; ++rank)
				{
					if (pr[class_idx][rank].recall		>= cur_recall and
						pr[class_idx][rank].precision	> cur_precision)
					{
						cur_precision = pr[class_idx][rank].precision;
					}
				}
				avg_precision += cur_precision;
			}
			avg_precision = avg_precision / map_points;
		}

		// ---- Per-class stats at the SAME conf_thresh as global F1 ----
		const int tp = shared_info.tp_for_thresh_per_class[class_idx];
		const int fp = shared_info.fp_for_thresh_per_class[class_idx];
		const int fn = std::max(0, gt_i - tp);

		const float diag_avg_iou_at_thresh = (shared_info.tp_for_thresh_per_class[class_idx] + shared_info.fp_for_thresh_per_class[class_idx]) > 0 ? shared_info.avg_iou_per_class[class_idx] : 0.0f;

		float precision	= 0.0f;
		float recall	= 0.0f;
		float f1		= 0.0f;

		if (tp + fp > 0)
		{
			precision = static_cast<float>(tp) / static_cast<float>(tp + fp);
		}
		if (gt_i > 0)
		{
			recall = static_cast<float>(tp) / static_cast<float>(gt_i);
		}
		if (precision + recall > 0.0f)
		{
			f1 = 2.0f * precision * recall / (precision + recall);
		}

		*cfg_and_state.output
			<< Darknet::format_map_ap_row_values(
				class_idx,											// class_id
				shared_info.net.details->class_names[class_idx],	// name
				static_cast<float>(avg_precision),					// AP (threshold-free)
				tp,													// TP @ conf_thresh
				0,													// TN (not shown)
				fp,													// FP @ conf_thresh
				fn,													// FN @ conf_thresh
				gt_i,												// GT
				f1,													// F1 @ conf_thresh
				diag_avg_iou_at_thresh)								// diag IoU @ conf_thresh
			<< std::endl;

		// send the result of this class to the C++ side of things so we can include it the right chart
		Darknet::update_f1_in_new_charts(class_idx, f1);
		Darknet::update_accuracy_in_new_charts(class_idx, (float)avg_precision);

		mean_average_precision += avg_precision;
	}

	// Diagnostic summary (guard divisions)
	float cur_precision	= 0.0f;
	float cur_recall	= 0.0f;
	float f1_score		= 0.0f;

	const int det_denom = shared_info.tp_for_thresh + shared_info.fp_for_thresh;
	if (det_denom > 0)
	{
		cur_precision = (float)shared_info.tp_for_thresh / det_denom;
	}

	if (shared_info.unique_truth_count > 0)
	{
		cur_recall = (float)shared_info.tp_for_thresh / (float)shared_info.unique_truth_count;
	}

	if ((cur_precision + cur_recall) > 0.f)
	{
		f1_score = 2.f * cur_precision * cur_recall / (cur_precision + cur_recall);
	}

	*cfg_and_state.output
		<< ""						<< std::endl
		<< "-> for conf_thresh="	<< shared_info.thresh_calc_avg_iou
		<< ", precision="			<< cur_precision
		<< ", recall="				<< cur_recall
		<< ", F1 score="			<< f1_score
		<< ""						<< std::endl
		<< "-> for conf_thresh="	<< shared_info.thresh_calc_avg_iou
		<< ", TP="					<< shared_info.tp_for_thresh
		<< ", FP="					<< shared_info.fp_for_thresh
		<< ", FN="					<< shared_info.unique_truth_count - shared_info.tp_for_thresh
		<< ", average IoU="			<< shared_info.avg_iou * 100.0f << "%"
		<< ""						<< std::endl
		<< "-> IoU threshold="		<< shared_info.iou_threshold * 100.0f << "%, ";
	if (map_points)
	{
		*cfg_and_state.output << "used " << map_points << " recall points" << std::endl;
	}
	else
	{
		*cfg_and_state.output << "used area-under-curve for each unique recall" << std::endl;
	}

	mean_average_precision = (shared_info.number_of_classes > 0) ? (mean_average_precision / shared_info.number_of_classes) : 0.0;
	*cfg_and_state.output
		<< "-> mean average precision (mAP@" << std::setprecision(2) << iou_thresh << ")="
		<< Darknet::format_map_accuracy(mean_average_precision)
		<< std::endl;

	Darknet::update_f1_in_new_charts(-1, f1_score);

	// free memory
	for (int i = 0; i < shared_info.number_of_classes; ++i)
	{
		free(pr[i]);
	}
	free(pr);

	const auto timestamp_end = std::chrono::high_resolution_clock::now();

	*cfg_and_state.output << "mAP calculations took a total of " << Darknet::format_duration_string(timestamp_end - timestamp_start, 1, Darknet::EFormatDuration::kTrim) << "." << std::endl;

	if (existing_net)
	{
		restore_network_recurrent_state(*existing_net);
	}
	else
	{
		free_network(shared_info.net);
	}

	return mean_average_precision;
}
