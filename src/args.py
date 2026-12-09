import argparse
import os


def build_parser(*, include_eval=True):
    parser = argparse.ArgumentParser(description="PPO training and evaluation for Mario Kart 64")

    # Environment Args
    parser.add_argument("--num-envs", type=int, default=4,
                        help="Number of parallel BizHawk clients to connect to.")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="Host IP address to bind the server to.")
    parser.add_argument("--port", type=int, default=54321,
                        help="Port to listen on.")
    parser.add_argument("--frame-skip", type=int, default=4,
                        help="Number of frames to repeat each action (reduces network traffic).")
    parser.add_argument("--rom-path", type=str, default="rom/marioKart.n64",
                        help="Path to the .n64 ROM file.")
    parser.add_argument("--bizhawk-exe", type=str, default="./bizhawk/EmuHawk.exe",
                        help="Path to the BizHawk EmuHawk executable.")
    parser.add_argument("--lua-script", type=str, default="mk64_interface.lua",
                        help="Path to the Lua interface script.")
    parser.add_argument("--grid-cols", type=int, default=5,
                        help="Number of columns for the emulator window grid layout.")
    parser.add_argument("--grid-fraction", type=float, default=0.33,
                        help="Fraction of screen width to use for the emulator grid (0.0-1.0).")

    # PPO Hyperparameters
    parser.add_argument("--learning-rate", type=float, default=2.5e-4,
                        help="The learning rate of the optimizer (the starting rate for the adaptive schedule).")
    parser.add_argument("--lr-schedule", choices=("linear", "constant", "adaptive"), default="linear",
                        help="Learning-rate schedule: linear decay to 0 over training, constant, "
                             "or KL-adaptive (default: linear).")
    parser.add_argument("--desired-kl", type=float, default=0.01,
                        help="Target policy change (KL) per update for --lr-schedule adaptive.")
    parser.add_argument("--final-desired-kl", type=float, default=None,
                        help="KL target at the end of training for --lr-schedule adaptive "
                             "(default: --desired-kl, a constant target).")
    parser.add_argument("--kl-anneal-start", type=float, default=0.0,
                        help="Fraction of training after which the adaptive KL target moves linearly "
                             "from --desired-kl to --final-desired-kl (default: 0).")
    parser.add_argument("--min-lr", type=float, default=1e-6,
                        help="Lowest learning rate for --lr-schedule adaptive.")
    parser.add_argument("--max-lr", type=float, default=1e-3,
                        help="Highest learning rate for --lr-schedule adaptive.")
    parser.add_argument("--num-steps", type=int, default=2048,
                        help="Number of steps to run in each environment per policy rollout.")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="The discount factor gamma.")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="The lambda for the GAE calculation.")
    parser.add_argument("--num-minibatches", type=int, default=128,
                        help="The number of mini-batches.")
    parser.add_argument("--update-epochs", type=int, default=10,
                        help="The K epochs to update the policy.")
    parser.add_argument("--clip-coef", type=float, default=0.2,
                        help="The surrogate clipping coefficient.")
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="Coefficient of the entropy.")
    parser.add_argument("--vf-coef", type=float, default=0.5,
                        help="Coefficient of the value function.")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="The maximum norm for the gradient clipping.")

    # Training Args
    parser.add_argument("--seed", type=int, default=0,
                        help="PyTorch and NumPy random seed (0 through 4294967295; default: 0).")
    parser.add_argument("--total-timesteps", type=int, default=5_000_000,
                        help="Total training timesteps (ignored during evaluation).")
    parser.add_argument("--torch-deterministic", type=bool, default=True,
                        help="if toggled, `torch.backends.cudnn.deterministic=True`")
    parser.add_argument("--cuda", type=bool, default=True,
                        help="if toggled, cuda will be enabled by default")

    # Architecture Args
    parser.add_argument("--use-transformer", action="store_true", default=False,
                        help="Use the Transformer architecture instead of the MLP.")
    parser.add_argument("--seq-length", type=int, default=1024,
                        help="Context window length for the Transformer (number of observation frames to attend over).")

    # Misc Configuration
    parser.add_argument("--save-interval", type=int, default=10,
                        help="Save a model checkpoint every N updates.")
    parser.add_argument("--load-checkpoint", type=str, default=None,
                        help="Path to a .pth checkpoint to resume training or evaluate with --eval.")
    if include_eval:
        parser.add_argument("--eval", action="store_true",
                            help="Evaluate --load-checkpoint using the most likely actions, without training.")
        parser.add_argument("--eval-episodes", type=int, default=0,
                            help="With --eval, stop after this many completed or stuck races across all "
                                 "emulators and write eval_summary.json (0 = run until Ctrl+C).")
    else:
        parser.set_defaults(eval=False, eval_episodes=0)

    return parser


def validate_args(parser, args):
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    if args.eval_episodes < 0:
        parser.error("--eval-episodes must be 0 or more")
    if args.eval_episodes and not args.eval:
        parser.error("--eval-episodes requires --eval")
    if args.eval:
        if not args.load_checkpoint:
            parser.error("--eval requires --load-checkpoint")
        if not os.path.isfile(args.load_checkpoint):
            parser.error(f"Checkpoint file not found: {args.load_checkpoint}")
    else:
        args.batch_size = int(args.num_envs * args.num_steps)
        args.minibatch_size = int(args.batch_size // args.num_minibatches)
        if args.lr_schedule == "adaptive":
            if not args.desired_kl > 0:
                parser.error("--desired-kl must be positive")
            if args.final_desired_kl is None:
                args.final_desired_kl = args.desired_kl
            if not 0 < args.final_desired_kl <= args.desired_kl:
                parser.error("--final-desired-kl must be positive and at most --desired-kl")
            if not 0 <= args.kl_anneal_start < 1:
                parser.error("--kl-anneal-start must be at least 0 and below 1")
            if not 0 < args.min_lr <= args.learning_rate <= args.max_lr:
                parser.error("--lr-schedule adaptive requires 0 < --min-lr <= --learning-rate <= --max-lr")
    return args


def parse_args(argv=None):
    parser = build_parser()
    return validate_args(parser, parser.parse_args(argv))
