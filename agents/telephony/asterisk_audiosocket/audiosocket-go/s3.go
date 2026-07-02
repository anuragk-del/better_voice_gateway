package main

import (
	"context"
	"fmt"
	"os"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsconfig "github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/feature/s3/manager"
	"github.com/aws/aws-sdk-go-v2/service/s3"
)

// s3Uploader streams recording files to S3. A single uploader (and underlying
// HTTP client) is shared across all calls — unlike the Node adapter which built
// a new S3 client per recording.
//
// Credential resolution improves on the Node version: static S3_ACCESS_KEY /
// S3_SECRET are used when provided, otherwise the default AWS chain is used so
// IAM roles / IRSA work on EKS without baking keys into the environment.
type s3Uploader struct {
	up         *manager.Uploader
	bucket     string
	prefix     string
	region     string
	cloudfront string
}

func newS3Uploader(ctx context.Context, cfg *Config) (*s3Uploader, error) {
	opts := []func(*awsconfig.LoadOptions) error{awsconfig.WithRegion(cfg.AWSRegion)}
	if cfg.S3AccessKey != "" && cfg.S3Secret != "" {
		opts = append(opts, awsconfig.WithCredentialsProvider(
			credentials.NewStaticCredentialsProvider(cfg.S3AccessKey, cfg.S3Secret, ""),
		))
	}
	awsCfg, err := awsconfig.LoadDefaultConfig(ctx, opts...)
	if err != nil {
		return nil, err
	}
	client := s3.NewFromConfig(awsCfg)
	return &s3Uploader{
		up:         manager.NewUploader(client),
		bucket:     cfg.S3Bucket,
		prefix:     cfg.S3Prefix,
		region:     cfg.AWSRegion,
		cloudfront: cfg.RecCloudfront,
	}, nil
}

// upload streams the file at path to s3://bucket/key (constant memory).
func (u *s3Uploader) upload(ctx context.Context, key, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	_, err = u.up.Upload(ctx, &s3.PutObjectInput{
		Bucket:      aws.String(u.bucket),
		Key:         aws.String(key),
		Body:        f,
		ContentType: aws.String("audio/wav"),
	})
	return err
}

// url returns the public URL for an uploaded object (CloudFront when set,
// otherwise the virtual-hosted S3 URL).
func (u *s3Uploader) url(key string) string {
	base := fmt.Sprintf("https://%s.s3.%s.amazonaws.com", u.bucket, u.region)
	if u.cloudfront != "" {
		base = strings.TrimRight(u.cloudfront, "/")
	}
	return base + "/" + key
}
