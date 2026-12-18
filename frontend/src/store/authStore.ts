import type { Session } from "@supabase/supabase-js";
import { create } from "zustand";
import { getSupabaseClient, isSupabaseConfigured } from "@/lib/supabase";
import { fetchAuthProfile } from "@/services/api";
import type { AuthProfile } from "@/types/auth";

interface AuthState {
  session: Session | null;
  accessToken: string | null;
  profile: AuthProfile | null;
  isInitializing: boolean;
  isSubmitting: boolean;
  authError: string | null;
  signUpSuccessMessage: string | null;
  initializeAuth: () => () => void;
  signIn: (email: string, password: string) => Promise<boolean>;
  signUp: (email: string, password: string, fullName: string) => Promise<boolean>;
  resetPassword: (email: string) => Promise<boolean>;
  signOut: () => Promise<void>;
  refreshProfile: () => Promise<void>;
  clearMessages: () => void;
  handleSessionExpired: () => void;
}

export const useAuthStore = create<AuthState>((set, get) => ({
  session: null,
  accessToken: null,
  profile: null,
  isInitializing: true,
  isSubmitting: false,
  authError: null,
  signUpSuccessMessage: null,

  initializeAuth: () => {
    const client = getSupabaseClient();
    if (!client || !isSupabaseConfigured) {
      set({ isInitializing: false, session: null, accessToken: null, profile: null });
      return () => {};
    }

    let active = true;

    const syncSession = async (nextSession: Session | null) => {
      if (!active) return;
      if (!nextSession?.access_token) {
        set({
          session: null,
          accessToken: null,
          profile: null,
          isInitializing: false,
        });
        return;
      }

      set({
        session: nextSession,
        accessToken: nextSession.access_token,
      });

      try {
        const profile = await fetchAuthProfile();
        if (active) {
          set({ profile, authError: null, isInitializing: false });
        }
      } catch (err) {
        if (active) {
          const message = err instanceof Error ? err.message : "Failed to verify session profile";
          set({
            profile: null,
            authError: message,
            isInitializing: false,
          });
        }
      }
    };

    void client.auth.getSession().then(({ data }) => {
      void syncSession(data.session);
    });

    const { data: listener } = client.auth.onAuthStateChange((_event, nextSession) => {
      void syncSession(nextSession);
    });

    return () => {
      active = false;
      listener.subscription.unsubscribe();
    };
  },

  signIn: async (email, password) => {
    const client = getSupabaseClient();
    if (!client) {
      set({ authError: "Supabase Auth is not configured in frontend/.env." });
      return false;
    }

    set({ isSubmitting: true, authError: null, signUpSuccessMessage: null });
    const { data, error } = await client.auth.signInWithPassword({ email, password });
    if (error || !data.session) {
      set({
        isSubmitting: false,
        authError: error?.message ?? "Unable to sign in with those credentials.",
      });
      return false;
    }

    set({
      session: data.session,
      accessToken: data.session.access_token,
    });

    try {
      const profile = await fetchAuthProfile();
      set({ profile, isSubmitting: false, authError: null });
      return true;
    } catch (err) {
      await client.auth.signOut();
      set({
        session: null,
        accessToken: null,
        profile: null,
        isSubmitting: false,
        authError:
          err instanceof Error
            ? err.message
            : "Backend verification failed. Check backend SUPABASE_URL configuration.",
      });
      return false;
    }
  },

  signUp: async (email, password, fullName) => {
    const client = getSupabaseClient();
    if (!client) {
      set({ authError: "Supabase Auth is not configured in frontend/.env." });
      return false;
    }

    set({ isSubmitting: true, authError: null, signUpSuccessMessage: null });
    const { data, error } = await client.auth.signUp({
      email,
      password,
      options: {
        data: { full_name: fullName.trim() },
      },
    });

    if (error) {
      set({ isSubmitting: false, authError: error.message });
      return false;
    }

    if (Array.isArray(data.user?.identities) && data.user.identities.length === 0) {
      set({
        isSubmitting: false,
        authError:
          "An account with this email already exists. Switch to Sign In or click Forgot password.",
      });
      return false;
    }

    if (data.session) {
      set({
        session: data.session,
        accessToken: data.session.access_token,
      });
      try {
        const profile = await fetchAuthProfile();
        set({ profile, isSubmitting: false, authError: null });
        return true;
      } catch (err) {
        set({
          isSubmitting: false,
          authError: err instanceof Error ? err.message : "Failed to verify signed-up session.",
        });
        return false;
      }
    }

    set({
      isSubmitting: false,
      signUpSuccessMessage:
        "Account created. Check your email to confirm your address before signing in.",
    });
    return true;
  },

  resetPassword: async (email) => {
    const client = getSupabaseClient();
    if (!client) {
      set({ authError: "Supabase Auth is not configured in frontend/.env." });
      return false;
    }
    const cleanEmail = email.trim();
    if (!cleanEmail) {
      set({ authError: "Enter your email address first to reset your password." });
      return false;
    }
    set({ isSubmitting: true, authError: null, signUpSuccessMessage: null });
    const { error } = await client.auth.resetPasswordForEmail(cleanEmail, {
      redirectTo: `${window.location.origin}/login`,
    });
    if (error) {
      set({ isSubmitting: false, authError: error.message });
      return false;
    }
    set({
      isSubmitting: false,
      signUpSuccessMessage: `Password reset email sent to ${cleanEmail}. Check your inbox.`,
    });
    return true;
  },

  signOut: async () => {
    const client = getSupabaseClient();
    if (client) {
      await client.auth.signOut();
    }
    set({
      session: null,
      accessToken: null,
      profile: null,
      authError: null,
      signUpSuccessMessage: null,
    });
  },

  refreshProfile: async () => {
    if (!get().accessToken) return;
    const profile = await fetchAuthProfile();
    set({ profile });
  },

  clearMessages: () => set({ authError: null, signUpSuccessMessage: null }),

  handleSessionExpired: () => {
    const client = getSupabaseClient();
    if (client) {
      void client.auth.signOut();
    }
    set({
      session: null,
      accessToken: null,
      profile: null,
      authError: "Your session expired or is no longer valid. Please sign in again.",
    });
  },
}));

export function getActiveAccessToken(): string | null {
  return useAuthStore.getState().accessToken;
}

