#include "darknet_internal.hpp"
#include "convolutional_layer.hpp"

#include <algorithm>
#include <array>
#include <iomanip>
#include <memory>
#include <sstream>


// Reuse the layer reader in weights.cpp for Joseph's pre-version files.
size_t load_convolutional_weights(Darknet::Layer & layer, std::FILE * file);


// Joseph Redmon's original examples: https://pjreddie.com/darknet/nightmare/
namespace Darknet::Nightmare
{
	namespace
	{
		auto & cfg_and_state = CfgAndState::get();

		struct Options
		{
			std::filesystem::path cfg, weights, image, prefix;
			int layer = 0, range = 1, rounds = 1, iters = 10, octaves = 4;
			int norm = 1, smooth = 1;
			float zoom = 1, rate = 0.04f, thresh = 1, rotate = 0, momentum = 0.9f, lambda = 0.01f;
			bool reconstruct = false;
			std::optional<unsigned int> seed;
		};


		Options parse_options(const VStr & args)
		{
			if (args.size() < 4)
			{
				throw std::invalid_argument("expected <cfg> <weights> <image> <layer>");
			}

			Options options;
			options.cfg = args[0];
			options.weights = args[1];
			options.image = args[2];
			// Joseph's examples predate the move to cfg/unsupported.
			const auto cfg_name = options.cfg.filename();
			if ((cfg_name == "vgg-conv.cfg" or cfg_name == "jnet-conv.cfg") and not std::filesystem::exists(options.cfg))
			{
				options.cfg = options.cfg.parent_path() / "unsupported" / cfg_name;
			}
			for (const auto & path : {options.cfg, options.weights, options.image})
			{
				if (not std::filesystem::is_regular_file(path) or not std::ifstream(path, std::ios::binary))
				{
					throw std::invalid_argument("cannot read " + path.string());
				}
			}

			const std::map<std::string, int &> integers =
			{
				{"range", options.range}, {"rounds", options.rounds}, {"iters", options.iters}, {"octaves", options.octaves},
				{"norm", options.norm}, {"smooth", options.smooth}
			};
			const std::map<std::string, float &> reals =
			{
				{"zoom", options.zoom}, {"rate", options.rate}, {"thresh", options.thresh},
				{"rotate", options.rotate}, {"momentum", options.momentum}, {"lambda", options.lambda}
			};
			const auto number = [](const std::string & text, auto & value, const std::string & name)
			{
				std::istringstream stream(text);
				if (not (stream >> value) or not stream.eof() or not std::isfinite(value))
				{
					throw std::invalid_argument("invalid " + name + " value '" + text + "'");
				}
			};

			number(args[3], options.layer, "layer");
			SStr seen;
			for (size_t i = 4; i < args.size(); ++i)
			{
				const auto & flag = args[i];
				const auto name = convert_to_lowercase_alphanum(flag);
				if (flag.empty() or flag.front() != '-' or not seen.insert(name).second)
				{
					throw std::invalid_argument("unexpected or repeated option " + flag);
				}

				if (name == "reconstruct")
				{
					options.reconstruct = true;
				}
				else if (name == "dontshow" or name == "noshow" or name == "verbose" or name == "trace" or name == "cudadebugsync" or
					name == "colour" or name == "color" or name == "nocolour" or name == "nocolor")
				{
					continue; // Already handled by the CLI.
				}
				else if (++i == args.size())
				{
					throw std::invalid_argument("missing value after " + flag);
				}
				else if (integers.count(name))
				{
					number(args[i], integers.at(name), flag);
				}
				else if (reals.count(name))
				{
					number(args[i], reals.at(name), flag);
				}
				else if (name == "seed" and not args[i].empty() and args[i].front() != '-')
				{
					number(args[i], options.seed.emplace(), flag);
				}
				else if (name == "prefix" and not args[i].empty() and args[i].front() != '-')
				{
					options.prefix = args[i];
				}
				else if (name != "log")
				{
					throw std::invalid_argument("invalid option or value for " + flag);
				}
			}

			if (options.range < 1 or options.rounds < 1 or options.iters < 1 or options.octaves < 1 or options.rate <= 0 or options.zoom <= 0)
			{
				throw std::invalid_argument("-range, -rounds, -iters, -octaves, -rate and -zoom must be positive");
			}
			if (options.norm < 0 or options.norm > 1 or options.smooth < 0 or options.lambda < 0 or options.momentum < 0 or options.momentum >= 1)
			{
				throw std::invalid_argument("expected -norm 0 or 1, nonnegative -smooth and -lambda, and 0 <= -momentum < 1");
			}
#ifdef DARKNET_GPU
			if (cfg_and_state.gpu_index < 0)
			{
				throw std::invalid_argument("a GPU build requires a nonnegative GPU index");
			}
#endif
			return options;
		}


		// Darknet planes are RGB. OpenCV reads, transforms and writes interleaved BGR.
		std::vector<cv::Mat> bgr_planes(VFloat & buffer, const cv::Size size, const int channels)
		{
			std::vector<cv::Mat> planes;
			for (int c = channels - 1; c >= 0; --c)
			{
				planes.emplace_back(size, CV_32F, buffer.data() + c * size.area());
			}
			return planes;
		}


		/** Compute a fresh image gradient without changing the model weights.
		 * Capture the source features once for reconstruction. The target owns its
		 * copy, as subsequent forward passes overwrite the layer's output.
		 */
		cv::Mat image_gradient(Network & net, const cv::Mat & source, const int layer,
			const float threshold, VFloat * target = nullptr)
		{
			TAT(TATPARMS);

			// A route after upsampling needs both branches to have the same size.
			// Pad only for the network pass, then crop the gradient back below.
			cv::Mat image = source;
			const int step = net.resize_step;
			if (step > 1)
			{
				cv::copyMakeBorder(source, image, 0, (step - source.rows % step) % step,
					0, (step - source.cols % step) % step, cv::BORDER_CONSTANT);
			}
			if (net.w != image.cols or net.h != image.rows)
			{
				resize_network(&net, image.cols, image.rows);
			}
			auto & last = net.layers[layer];
			VFloat input(image.total() * image.channels());
			auto planes = bgr_planes(input, image.size(), net.c);
			cv::split(image, planes);

			NetworkState state{};
			state.net = net;
			state.net.n = layer + 1;
			state.workspace = net.workspace;
#ifdef DARKNET_GPU
			cuda_push_array(net.input_state_gpu, input.data(), input.size());
			float * const pixels = net.input_state_gpu;
#else
			float * const pixels = input.data();
#endif
			state.input = pixels;
			for (int i = 0; i <= layer; ++i)
			{
				auto & current = net.layers[i];
				state.index = i;
				// Pooling must remember the winning indices. Detection heads must
				// only compute activations, since we have no training labels.
				state.train = current.type != ELayerType::YOLO;
#ifdef DARKNET_GPU
				fill_ongpu(current.outputs, 0, current.delta_gpu, 1);
				current.forward_gpu(current, state);
				state.input = current.output_gpu;
#else
				std::fill_n(current.delta, current.outputs, 0.0f);
				current.forward(current, state);
				state.input = current.output;
#endif
			}
#ifdef DARKNET_GPU
			// cuda_pull_array waits for the network stream before the host reads.
			// GPU convolution layers have no host delta. Reuse the host copy
			// of the activations. Backpropagation reads the device copy.
			cuda_pull_array(last.output_gpu, last.output, last.outputs);
#endif
			float * const direction = last.delta ? last.delta : last.output;
			const cv::Mat features(1, last.outputs, CV_32F, last.output);
			if (not cv::checkRange(features))
			{
				throw std::runtime_error("nonfinite layer output");
			}
			if (target and target->empty())
			{
				target->assign(last.output, last.output + last.outputs);
				return {};
			}
			if (target)
			{
				for (int i = 0; i < last.outputs; ++i)
				{
					direction[i] = target->at(i) - last.output[i];
				}
			}
			else
			{
				cv::Scalar mean, sigma;
				cv::meanStdDev(features, mean, sigma);
				const double cutoff = mean[0] + threshold * sigma[0];
				for (int i = 0; i < last.outputs; ++i)
				{
					direction[i] = last.output[i] > cutoff ? last.output[i] : 0.0f;
				}
			}

			if (last.type == ELayerType::YOLO)
			{
				// YOLO backward expects derivatives with respect to the logits.
				// Only x, y, objectness and class scores use a sigmoid.
				for (int i = 0; i < last.outputs; ++i)
				{
					const int entry = (i / (last.w * last.h)) % (last.classes + 5);
					const float scale = entry < 2 ? last.scale_x_y : 1.0f;
					direction[i] *= scale;
					if (not last.new_coords and (entry < 2 or entry >= 4) and scale != 0)
					{
						const float p = (last.output[i] - 0.5f) / scale + 0.5f;
						direction[i] *= p * (1 - p);
					}
				}
			}
			VFloat delta(input.size());
			state.input = pixels;
#ifdef DARKNET_GPU
			std::unique_ptr<float, decltype(&cuda_free)> device_delta(cuda_make_array(delta.data(), delta.size()), cuda_free);
			state.delta = device_delta.get();
			cuda_push_array(last.delta_gpu, direction, last.outputs);
			backward_network_gpu(state.net, state);
			cuda_pull_array(state.delta, delta.data(), delta.size());
#else
			state.delta = delta.data();
			backward_network(state.net, state);
#endif
			cv::Mat result;
			cv::merge(bgr_planes(delta, image.size(), net.c), result);
			return result(cv::Rect({}, source.size()));
		}


		void dream_step(Network & net, cv::Mat & image, const Options & options, std::mt19937 & rng, const int layer, const cv::Size size)
		{
			std::uniform_int_distribution<int> jitter(-8, 7);
			const int dx = jitter(rng);
			const int dy = jitter(rng);
			const cv::Matx23d shift(1, 0, dx, 0, 1, dy);
			const bool flip = std::bernoulli_distribution{}(rng);
			cv::Mat sample;
			cv::warpAffine(image, sample, shift, image.size(), cv::INTER_NEAREST, cv::BORDER_WRAP);
			cv::resize(sample, sample, size);
			if (flip)
			{
				cv::flip(sample, sample, 1);
			}

			cv::Mat gradient = image_gradient(net, sample, layer, options.thresh);
			if (flip)
			{
				cv::flip(gradient, gradient, 1);
			}
			cv::resize(gradient, gradient, image.size());
			cv::Mat update;
			cv::warpAffine(gradient, update, shift, image.size(), cv::INTER_NEAREST | cv::WARP_INVERSE_MAP, cv::BORDER_WRAP);
			if (options.norm)
			{
				cv::Scalar mean, sigma;
				cv::meanStdDev(update.reshape(1), mean, sigma);
				if (sigma[0] <= 1e-12)
				{
					return;
				}
				update.convertTo(update, -1, 1.0 / sigma[0], -mean[0] / sigma[0]);
			}
			cv::scaleAdd(update, options.rate, image, image);
		}


		void reconstruct_step(Network & net, cv::Mat & image, cv::Mat & velocity, VFloat & target, const Options & options)
		{
			cv::Mat gradient = image_gradient(net, image, options.layer, options.thresh, &target);
			// Keep strong features from saturating the image in one step.
			const double rms = cv::norm(gradient) / std::sqrt(image.total() * image.channels());
			if (rms > 1)
			{
				gradient /= rms;
			}
			if (options.smooth and options.lambda > 0)
			{
				const int radius = std::min(options.smooth, std::max(image.cols, image.rows));
				cv::Mat average;
				cv::blur(image, average, cv::Size(2 * radius + 1, 2 * radius + 1));
				gradient += options.lambda * (average - image);
			}
			cv::scaleAdd(velocity, options.momentum, gradient, velocity);
			cv::scaleAdd(velocity, options.rate, image, image);
		}


#ifndef DARKNET_GPU
		// CPU col2im clears its destination. Preserve the gradient that the
		// other branch has already contributed to the same input.
		void backward_branch(Layer & conv, NetworkState state)
		{
			VFloat skip(state.delta, state.delta + conv.inputs);
			backward_convolutional_layer(conv, state);
			axpy_cpu(conv.inputs, 1, skip.data(), 1, state.delta, 1);
		}
#endif


		void load_nightmare_weights(Network & net, const std::filesystem::path & path)
		{
			TAT(TATPARMS);

			const std::string filename = path.string();
			const auto close_file = [](std::FILE * fp) { std::fclose(fp); };
			std::unique_ptr<std::FILE, decltype(close_file)> file(std::fopen(filename.c_str(), "rb"), close_file);
			std::array<uint32_t, 4> header{};
			if (not file or std::fread(header.data(), sizeof(header.front()), header.size(), file.get()) != header.size())
			{
				throw std::invalid_argument("cannot read weights header from " + filename);
			}

			if (header[0] <= 1000 and header[1] <= 1000)
			{
				file.reset();
				::load_weights(&net, filename.c_str());
				return;
			}

			// Pre-version VGG/JNet files store three positive IEEE-754 floats
			// (learning rate, momentum, decay) followed by a 32-bit seen count.
			const bool legacy = std::all_of(header.begin(), header.begin() + 3,
				[](const uint32_t bits) { return bits > 0 and bits < 0x7f800000u; });
			if (not legacy)
			{
				throw std::invalid_argument("invalid weights header in " + filename);
			}

			auto remaining = std::filesystem::file_size(path) - header.size() * sizeof(header.front());
			for (int i = 0; i < net.n; ++i)
			{
				auto & layer = net.layers[i];
				if (layer.dontload or layer.share_layer or layer.type != ELayerType::CONVOLUTIONAL)
				{
					continue;
				}
				const uintmax_t values_per_filter = layer.batch_normalize and not layer.dontloadscales ? 4 : 1;
				if (sizeof(float) * (values_per_filter * layer.n + layer.nweights) > remaining)
				{
					throw std::invalid_argument("truncated legacy weights at layer " + std::to_string(i) + ": " + filename);
				}
				remaining -= ::load_convolutional_weights(layer, file.get());
			}
			if (remaining != 0)
			{
				throw std::invalid_argument("legacy weights contain extra data: " + filename);
			}

			net.details->weights_path = path;
			*net.seen = header[3];
			*net.cur_iteration = get_current_batch(net);
		}


		void prepare_network(Network & net, const int last)
		{
			// Keep the full set of possible targets at the same size, including
			// layers skipped on the previous iteration. Discard the unused tail.
			while (net.n > last + 1)
			{
				free_layer(net.layers[--net.n]);
			}
			fuse_conv_batchnorm(net);
			net.cudnn_half = 0;
			net.loss_scale = 1;
			bool align = false;
			for (int i = 0; i < net.n; ++i)
			{
				auto & l = net.layers[i];
				switch (l.type)
				{
					case ELayerType::CONVOLUTIONAL:
						// After fusion we only need the input gradient. Skip cuDNN's
						// filter gradient, which is only used to train weights.
						l.train_only_bn = 1;
						break;
					case ELayerType::MAXPOOL:
					case ELayerType::AVGPOOL:
					case ELayerType::YOLO:
						break;
					case ELayerType::ROUTE:
					case ELayerType::SHORTCUT:
#ifndef DARKNET_GPU
						for (int k = 0; k < l.n; ++k)
						{
							auto & next = net.layers[l.input_layers[k] + 1];
							if (next.type == ELayerType::CONVOLUTIONAL)
							{
								next.backward = backward_branch;
							}
						}
#endif
						break;
					case ELayerType::UPSAMPLE:
						align = true;
						break;
					default:
						throw std::invalid_argument("cannot backpropagate through [" + to_string(l.type) + "] at layer " + std::to_string(i));
				}
				if (l.binary or l.xnor or l.antialiasing or l.maxpool_depth or l.embedding_output)
				{
					throw std::invalid_argument("unsupported feature layer " + std::to_string(i));
				}
				l.stream = l.wait_stream_id = -1;
				l.assisted_excitation = 0;
				l.delta_normalizer = 1;
			}
			if (not align)
			{
				net.resize_step = 1;
			}
			if (net.c != 1 and net.c != 3)
			{
				throw std::invalid_argument("expected a network with 1 or 3 input channels");
			}
		}


		void generate(const Options & options)
		{
			CfgFile cfg(options.cfg);
			const int range = options.reconstruct ? 1 : options.range;
			const int first = options.layer >= 0 ? options.layer - range / 2 : -1;
			if (first < 0 or static_cast<size_t>(first) + range > cfg.sections.size())
			{
				throw std::invalid_argument("layer and -range must fit within " + std::to_string(cfg.sections.size()) + " zero-based layers");
			}
			const int last = first + range - 1;
			if (cfg.network_section.find_int("width", 0) < 2 or cfg.network_section.find_int("height", 0) < 2)
			{
				throw std::invalid_argument("expected an image network with width and height of at least 2");
			}

			// Request backward buffers, but never allocate a training-sized batch.
			// Each layer needs its own delta across random changes in image size.
			for (const auto key : {"batch", "subdivisions", "time_steps", "optimized_memory"})
			{
				cfg.network_section.lines.erase(key);
			}
			for (auto & section : cfg.sections)
			{
				section.lines.erase("stopbackward");
				section.lines.erase("onlyforward");
			}
			auto & net = cfg.create_network(0, 1);
#ifdef DARKNET_GPU
			// For zero workspace create_network() returns a host allocation.
			// Both resize_network() and free_network() expect a device pointer.
			if (cfg.parms.workspace_size == 0)
			{
				std::free(net.workspace);
				net.workspace = cuda_make_array(nullptr, 1);
			}
#endif
			const auto release = [](Network * network) { free_network(*network); };
			const std::unique_ptr<Network, decltype(release)> owner(&net, release);
			load_nightmare_weights(net, options.weights);
			prepare_network(net, last);

			cv::Mat image = cv::imread(options.image.string(), net.c == 1 ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR);
			if (image.empty())
			{
				throw std::invalid_argument("cannot decode " + options.image.string());
			}
			image.convertTo(image, CV_32F, 1.0 / 255.0);
			const int small = std::min(image.cols, image.rows);
			if (options.zoom < 1.0 / small or options.zoom > small)
			{
				throw std::invalid_argument("-zoom is too extreme for the input image size");
			}
			if (not options.prefix.empty())
			{
				std::filesystem::create_directories(options.prefix);
			}

			bool show = cfg_and_state.is_shown;
#ifdef __linux__
			const auto display = std::getenv("DISPLAY");
			const auto wayland = std::getenv("WAYLAND_DISPLAY");
			show = show and ((display and *display) or (wayland and *wayland));
#endif
			if (show)
			{
				cv::imshow("original image", image);
				cv::waitKey(1);
			}

			std::vector<cv::Size> sizes;
			double scale = 1;
			for (int i = 0; i < (options.reconstruct ? 1 : options.octaves); ++i, scale *= 0.75)
			{
				cv::Size size(image.cols * scale, image.rows * scale);
				if (size.empty())
				{
					throw std::invalid_argument("image too small, use fewer -octaves");
				}
				sizes.push_back(size);
			}

			std::mt19937 rng(options.seed ? *options.seed : std::random_device{}());
			std::uniform_int_distribution<int> layer(first, last);
			std::uniform_int_distribution<int> octave(0, sizes.size() - 1);
			VFloat target;
			cv::Mat velocity;
			if (options.reconstruct)
			{
				image_gradient(net, image, options.layer, options.thresh, &target);
				cv::RNG(rng()).fill(image, cv::RNG::NORMAL, 0.5, 0.25);
				velocity = cv::Mat::zeros(image.size(), image.type());
			}

			for (int round = 0; round < options.rounds; ++round)
			{
				*cfg_and_state.output << "Nightmare round " << round + 1 << " of " << options.rounds << std::endl;
				for (int iter = 0; iter < options.iters; ++iter)
				{
					if (options.reconstruct)
					{
						reconstruct_step(net, image, velocity, target, options);
					}
					else
					{
						const int selected = layer(rng);
						dream_step(net, image, options, rng, selected, sizes[octave(rng)]);
					}
					if (not cv::checkRange(image))
					{
						throw std::runtime_error("nonfinite image update, try a lower -rate");
					}
					cv::max(image, 0, image);
					cv::min(image, 1, image);
				}

				std::ostringstream stem;
				stem << options.image.stem().string() << "_" << options.cfg.stem().string() << "_"
					<< options.layer << "_" << std::setw(6) << std::setfill('0') << round << ".jpg";
				const auto path = options.prefix / stem.str();
				cv::Mat saved;
				image.convertTo(saved, CV_8U, 255);
				if (not cv::imwrite(path.string(), saved))
				{
					throw std::runtime_error("cannot write " + path.string());
				}
				*cfg_and_state.output << "Saved " << path << std::endl;

				if (show)
				{
					cv::imshow("results", saved);
					cv::waitKey(round + 1 == options.rounds ? 0 : 20);
				}
				if (round + 1 < options.rounds and (options.zoom != 1 or options.rotate != 0))
				{
					const cv::Point2f center((image.cols - 1) / 2.0f, (image.rows - 1) / 2.0f);
					const auto transform = cv::getRotationMatrix2D(center, options.rotate * 180.0 / CV_PI, 1.0 / options.zoom);
					cv::Mat transformed;
					cv::warpAffine(image, transformed, transform, image.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
					image = transformed;
					velocity.setTo(0);
				}
			}
		}
	}
}


void run_nightmare(const int argc, char ** argv)
{
	TAT(TATPARMS);

	using namespace Darknet::Nightmare;

	// The CLI removes -i and -cuda_debug_sync and leaves null entries at the end.
	Darknet::VStr arguments;
	for (int i = 2; i < argc and argv[i]; ++i)
	{
		arguments.emplace_back(argv[i]);
	}

	if (arguments.empty() or arguments.front() == "--help" or arguments.front() == "-h")
	{
		*cfg_and_state.output
			<< "Usage: darknet nightmare <cfg> <weights> <image> <layer> [options]\n"
			<< "Example: darknet nightmare cfg/unsupported/vgg-conv.cfg vgg-conv.weights artwork/scream.jpg 10\n"
			<< "  -rounds 1  -iters 10  -rate 0.04  -zoom 1  -rotate 0 (radians)\n"
			<< "  -range 1  -octaves 4  -thresh 1  -norm 1  -seed N\n"
			<< "  -reconstruct  -momentum 0.9  -lambda 0.01  -smooth 1\n"
			<< "  -prefix DIR  -dont_show  -i GPU\n";
		if (arguments.empty())
		{
			std::exit(EXIT_FAILURE);
		}
		return;
	}

	try
	{
		generate(parse_options(arguments));
	}
	catch (const std::exception & error)
	{
		*cfg_and_state.output << "Nightmare: " << error.what() << "\nRun 'darknet nightmare --help' for usage." << std::endl;
		std::exit(EXIT_FAILURE);
	}
}
