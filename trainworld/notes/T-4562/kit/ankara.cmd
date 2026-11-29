@echo off
rem T-4562 Ankara takes in Sincan (PR 46), with -All Turkey's rows on the turkey module (PR 45). notes/T-4562.md "The job".
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\anita\projects\maps\trainworld\notes\T-4562\kit\ankara.ps1" %*
