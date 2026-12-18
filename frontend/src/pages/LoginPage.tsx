import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import {
  ArrowLeft,
  CheckCircle2,
  Eye,
  EyeOff,
  HeartPulse,
  KeyRound,
  Lock,
  Mail,
  ShieldCheck,
  UserPlus,
} from "lucide-react";
import { Link, Navigate, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { toast } from "sonner";
import commandArtwork from "@/assets/hospital-command-artwork.svg";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { isSupabaseConfigured } from "@/lib/supabase";
import { useAuthStore } from "@/store/authStore";

interface SignInValues {
  email: string;
  password: string;
}

interface SignUpValues {
  fullName: string;
  email: string;
  password: string;
}

export function LoginPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const initialMode = searchParams.get("mode") === "signup" ? "signup" : "signin";
  const [mode, setMode] = useState<"signin" | "signup">(initialMode);
  const [showSignInPassword, setShowSignInPassword] = useState(false);
  const [showSignUpPassword, setShowSignUpPassword] = useState(false);

  useEffect(() => {
    const requested = searchParams.get("mode") === "signup" ? "signup" : "signin";
    setMode(requested);
  }, [searchParams]);

  const accessToken = useAuthStore((state) => state.accessToken);
  const profile = useAuthStore((state) => state.profile);
  const isSubmitting = useAuthStore((state) => state.isSubmitting);
  const authError = useAuthStore((state) => state.authError);
  const signUpSuccessMessage = useAuthStore((state) => state.signUpSuccessMessage);
  const signIn = useAuthStore((state) => state.signIn);
  const signUp = useAuthStore((state) => state.signUp);
  const resetPassword = useAuthStore((state) => state.resetPassword);
  const clearMessages = useAuthStore((state) => state.clearMessages);

  const signInForm = useForm<SignInValues>({
    defaultValues: { email: "", password: "" },
  });
  const signUpForm = useForm<SignUpValues>({
    defaultValues: { fullName: "", email: "", password: "" },
  });

  const redirectTo =
    (location.state as { from?: { pathname?: string } } | null)?.from?.pathname || "/";

  if (accessToken && profile) {
    return <Navigate to={redirectTo} replace />;
  }

  const switchMode = (nextMode: "signin" | "signup") => {
    clearMessages();
    setMode(nextMode);
  };

  const handleSignIn = async (values: SignInValues) => {
    const ok = await signIn(values.email.trim(), values.password);
    if (ok) {
      toast.success("Signed in to HospitalAgent");
      navigate(redirectTo, { replace: true });
    }
  };

  const handleSignUp = async (values: SignUpValues) => {
    const ok = await signUp(values.email.trim(), values.password, values.fullName);
    if (ok) {
      const currentToken = useAuthStore.getState().accessToken;
      if (currentToken) {
        toast.success("Account created — signed in as coordinator");
        navigate(redirectTo, { replace: true });
      }
    }
  };

  return (
    <div className="grid min-h-screen bg-[#f4f7fb] lg:grid-cols-12">
      {/* Left clinical visual & security overview (desktop) */}
      <aside className="hidden flex-col justify-between bg-[#0b1938] p-10 text-white lg:col-span-5 lg:flex">
        <div className="space-y-8">
          <Link to="/" className="inline-flex items-center gap-2.5">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-white">
              <HeartPulse className="h-5 w-5" aria-hidden="true" />
            </span>
            <span className="text-sm font-bold tracking-tight text-white">HospitalAgent</span>
          </Link>

          <div className="space-y-3">
            <h2 className="text-2xl font-bold tracking-tight text-white">
              Clinical Resource Control Backed by Human Review
            </h2>
            <p className="text-sm leading-relaxed text-slate-300">
              Sign in with Supabase Auth to monitor beds, staff shifts, inventory, and review or
              approve operational allocation proposals.
            </p>
          </div>

          <div className="overflow-hidden rounded-2xl border border-white/15 bg-white/[0.04] p-2">
            <img
              src={commandArtwork}
              alt="Hospital operations wing telemetry illustration"
              className="h-auto w-full rounded-xl object-cover"
            />
          </div>
        </div>

        <ul className="space-y-2.5 text-xs text-slate-300">
          <li className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" aria-hidden="true" />
            FastAPI JWT verification on every endpoint &amp; WebSocket
          </li>
          <li className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" aria-hidden="true" />
            Default Coordinator sign-up with Admin-only bed approvals
          </li>
          <li className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" aria-hidden="true" />
            Immutable audit logs recorded on all decisions
          </li>
        </ul>
      </aside>

      {/* Right authentication panel */}
      <div className="flex flex-col justify-center px-4 py-10 sm:px-8 lg:col-span-7">
        <div className="mx-auto w-full max-w-md space-y-5">
          <div className="flex flex-col items-center text-center lg:items-start lg:text-left">
            <Link
              to="/"
              className="mb-4 inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 transition hover:text-blue-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              Back to HospitalAgent Overview
            </Link>
            <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-[#0b1938] to-blue-700 text-white shadow-xs lg:hidden">
              <HeartPulse className="h-5 w-5" aria-hidden="true" />
            </span>
            <h1 className="mt-3 text-2xl font-bold tracking-tight text-slate-900 lg:mt-0">
              HospitalAgent Operations
            </h1>
            <p className="mt-1 text-sm text-slate-500">
              Sign in with Supabase Auth to view capacity, submit bed requests, or review approvals.
            </p>
            <div className="mt-3 flex flex-wrap justify-center gap-2 lg:justify-start">
              <StatusBadge status="prototype" label="Supabase Auth + FastAPI RBAC" />
              <StatusBadge status="warning" label="Synthetic Prototype Data" />
            </div>
          </div>

        {!isSupabaseConfigured && (
          <NoticeBanner lead="Supabase Auth Setup Required:">
            Set <code className="font-mono font-semibold">VITE_SUPABASE_URL</code> and{" "}
            <code className="font-mono font-semibold">VITE_SUPABASE_PUBLISHABLE_KEY</code> in{" "}
            <code className="font-mono">frontend/.env</code>, plus{" "}
            <code className="font-mono font-semibold">SUPABASE_URL</code> in root{" "}
            <code className="font-mono">.env</code>, then restart Vite and FastAPI.
          </NoticeBanner>
        )}

        <Card className="border-slate-200/90 shadow-sm">
          <CardHeader className="border-b border-slate-100 pb-4">
            <div role="tablist" aria-label="Authentication mode" className="grid grid-cols-2 gap-2 rounded-xl bg-slate-100 p-1">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "signin"}
                onClick={() => switchMode("signin")}
                className={`rounded-lg px-3 py-2 text-xs font-semibold transition ${
                  mode === "signin"
                    ? "bg-white text-slate-900 shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Sign In
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "signup"}
                onClick={() => switchMode("signup")}
                className={`rounded-lg px-3 py-2 text-xs font-semibold transition ${
                  mode === "signup"
                    ? "bg-white text-slate-900 shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Create Account
              </button>
            </div>
            <CardTitle className="pt-2 text-base text-slate-900">
              {mode === "signin" ? "Sign in to your account" : "Register coordinator account"}
            </CardTitle>
          </CardHeader>

          <CardContent className="space-y-4 pt-5">
            {authError && (
              <div
                role="alert"
                className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-800"
              >
                {authError}
              </div>
            )}

            {signUpSuccessMessage && (
              <div
                role="status"
                className="rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs font-medium text-emerald-800"
              >
                {signUpSuccessMessage}
              </div>
            )}

            {mode === "signin" ? (
              <form
                onSubmit={signInForm.handleSubmit(handleSignIn)}
                className="space-y-4"
                noValidate
              >
                <label className="block space-y-1.5 text-xs font-medium text-slate-700">
                  <span>Email Address</span>
                  <div className="relative">
                    <Mail
                      className="pointer-events-none absolute top-3 left-3 h-4 w-4 text-slate-400"
                      aria-hidden="true"
                    />
                    <input
                      type="email"
                      autoComplete="email"
                      placeholder="name@hospital.org"
                      {...signInForm.register("email", {
                        required: "Email is required",
                      })}
                      className="h-10 w-full rounded-xl border border-slate-200 bg-white pr-3 pl-9 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                    />
                  </div>
                  {signInForm.formState.errors.email && (
                    <span className="block text-xs text-rose-600">
                      {signInForm.formState.errors.email.message}
                    </span>
                  )}
                </label>

                <label className="block space-y-1.5 text-xs font-medium text-slate-700">
                  <span className="flex items-center justify-between">
                    <span>Password</span>
                    <button
                      type="button"
                      onClick={() => void resetPassword(signInForm.getValues("email"))}
                      disabled={isSubmitting || !isSupabaseConfigured}
                      className="text-[11px] font-medium text-blue-700 hover:underline disabled:opacity-50"
                    >
                      Forgot password?
                    </button>
                  </span>
                  <div className="relative">
                    <Lock
                      className="pointer-events-none absolute top-3 left-3 h-4 w-4 text-slate-400"
                      aria-hidden="true"
                    />
                    <input
                      type={showSignInPassword ? "text" : "password"}
                      autoComplete="current-password"
                      placeholder="Enter your password"
                      {...signInForm.register("password", {
                        required: "Password is required",
                        minLength: { value: 6, message: "Minimum 6 characters" },
                      })}
                      className="h-10 w-full rounded-xl border border-slate-200 bg-white pr-10 pl-9 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => setShowSignInPassword((prev) => !prev)}
                      aria-label={showSignInPassword ? "Hide password" : "Show password"}
                      className="absolute top-2.5 right-2.5 rounded p-1 text-slate-400 hover:text-slate-700"
                    >
                      {showSignInPassword ? (
                        <EyeOff className="h-4 w-4" aria-hidden="true" />
                      ) : (
                        <Eye className="h-4 w-4" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                  {signInForm.formState.errors.password && (
                    <span className="block text-xs text-rose-600">
                      {signInForm.formState.errors.password.message}
                    </span>
                  )}
                </label>

                <Button
                  type="submit"
                  disabled={isSubmitting || !isSupabaseConfigured}
                  className="h-10 w-full"
                >
                  <KeyRound className="h-4 w-4" aria-hidden="true" />
                  {isSubmitting ? "Signing in…" : "Sign In"}
                </Button>
              </form>
            ) : (
              <form
                onSubmit={signUpForm.handleSubmit(handleSignUp)}
                className="space-y-4"
                noValidate
              >
                <label className="block space-y-1.5 text-xs font-medium text-slate-700">
                  <span>Full Name</span>
                  <input
                    type="text"
                    autoComplete="name"
                    placeholder="e.g. Jordan Patel, RN"
                    {...signUpForm.register("fullName", {
                      required: "Full name is required",
                      minLength: { value: 2, message: "Minimum 2 characters" },
                    })}
                    className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                  />
                  {signUpForm.formState.errors.fullName && (
                    <span className="block text-xs text-rose-600">
                      {signUpForm.formState.errors.fullName.message}
                    </span>
                  )}
                </label>

                <label className="block space-y-1.5 text-xs font-medium text-slate-700">
                  <span>Email Address</span>
                  <input
                    type="email"
                    autoComplete="email"
                    placeholder="name@hospital.org"
                    {...signUpForm.register("email", {
                      required: "Email is required",
                    })}
                    className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                  />
                  {signUpForm.formState.errors.email && (
                    <span className="block text-xs text-rose-600">
                      {signUpForm.formState.errors.email.message}
                    </span>
                  )}
                </label>

                <label className="block space-y-1.5 text-xs font-medium text-slate-700">
                  <span>Password</span>
                  <div className="relative">
                    <input
                      type={showSignUpPassword ? "text" : "password"}
                      autoComplete="new-password"
                      placeholder="At least 6 characters"
                      {...signUpForm.register("password", {
                        required: "Password is required",
                        minLength: { value: 6, message: "Minimum 6 characters" },
                      })}
                      className="h-10 w-full rounded-xl border border-slate-200 bg-white pr-10 pl-3 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => setShowSignUpPassword((prev) => !prev)}
                      aria-label={showSignUpPassword ? "Hide password" : "Show password"}
                      className="absolute top-2.5 right-2.5 rounded p-1 text-slate-400 hover:text-slate-700"
                    >
                      {showSignUpPassword ? (
                        <EyeOff className="h-4 w-4" aria-hidden="true" />
                      ) : (
                        <Eye className="h-4 w-4" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                  {signUpForm.formState.errors.password && (
                    <span className="block text-xs text-rose-600">
                      {signUpForm.formState.errors.password.message}
                    </span>
                  )}
                </label>

                <div className="flex items-start gap-2 rounded-xl border border-blue-100 bg-blue-50/70 p-3 text-[11px] leading-relaxed text-blue-950">
                  <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-blue-700" aria-hidden="true" />
                  <span>
                    New accounts default to <strong>Coordinator</strong> access (view capacity &amp;
                    submit bed requests). Bed approvals require <strong>Admin</strong> or{" "}
                    <strong>Operations Manager</strong> role assigned on the server.
                  </span>
                </div>

                <Button
                  type="submit"
                  disabled={isSubmitting || !isSupabaseConfigured}
                  className="h-10 w-full"
                >
                  <UserPlus className="h-4 w-4" aria-hidden="true" />
                  {isSubmitting ? "Creating account…" : "Create Account"}
                </Button>
              </form>
            )}
          </CardContent>
        </Card>
      </div>
      </div>
    </div>
  );
}
